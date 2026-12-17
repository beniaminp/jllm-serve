//! Port of `GgufTokenizerLlamaCpp.java`: the GGUF tokenizer against llama.cpp's own, on vocabularies written here
//! (vocabulary-only GGUF files, no weights).
//!
//! `gguf-tokenizer-llama-cpp gen DIR | check [options] | record FILE.gz | verify FILE.gz | stress DIR`
#![allow(clippy::collapsible_if)]
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

use crate::gguf_writer::GgufWriter;
use crate::gguf_tokenize::java_int_array;
use crate::hf_to_gguf::byte_chars;
use crate::tok_corpus::{hand_written, ALPHABETS};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use indexmap::IndexMap;
use jllm_formats::GgufFile;
use jllm_model::gguf::GgufModel;
use jllm_tokenizer::gguf_tokenizer::{CONTROL, USER_DEFINED};
use jllm_tokenizer::{gguf_pre, Tokenizer};
use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use unicode_general_category::{get_general_category, GeneralCategory};

const SEP: &str = "<|sep|>";
const USEP: &str = "<|usep|>";
const CHUNK: usize = 1500;
const RECORDED_RANDOMS: usize = 150;

struct JavaRandom {
    seed: u64,
}

impl JavaRandom {
    fn new(seed: i64) -> JavaRandom {
        JavaRandom { seed: ((seed as u64) ^ 0x5DEECE66D) & ((1u64 << 48) - 1) }
    }

    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(0x5DEECE66D).wrapping_add(0xB)) & ((1u64 << 48) - 1);
        (self.seed >> (48 - bits)) as i32
    }

    fn next_int_bound(&mut self, bound: i32) -> i32 {
        assert!(bound > 0);
        if (bound & (bound - 1)) == 0 {
            return (((bound as i64) * (self.next(31) as i64)) >> 31) as i32;
        }
        loop {
            let bits = self.next(31);
            let val = bits % bound;
            if bits.wrapping_sub(val).wrapping_add(bound - 1) >= 0 {
                return val;
            }
        }
    }

    fn next_bool(&mut self) -> bool {
        self.next(1) != 0
    }
}

fn enc(text: &str) -> String {
    let bc = byte_chars();
    let mut sb = String::new();
    for &b in text.as_bytes() {
        sb.push_str(&bc[b as usize]);
    }
    sb
}

#[derive(Clone)]
struct Bpe {
    tokens: Vec<String>,
    types: Vec<i32>,
    merges: Vec<String>,
    end_of_text: usize,
}

impl Bpe {
    fn build(seed: i64) -> Bpe {
        let bc = byte_chars();
        let mut tokens: Vec<String> = Vec::new();
        let mut types: Vec<i32> = Vec::new();
        let mut have: HashSet<String> = HashSet::new();
        for b in 0..256 {
            tokens.push(bc[b].clone());
            types.push(1);
            have.insert(bc[b].clone());
        }
        let mut merges: Vec<String> = Vec::new();
        let mut have_merge: HashSet<String> = HashSet::new();
        for word in [
            " the", "the", " and", "ing", "tion", "Hello", " Hello", "12", "123", "1234", "\n\n", "  ", "   ", "'s", "'re",
            "...", "http", "://", "\n ", "def", " def", "return", "    return", "世界", "你好", "é", "café",
        ] {
            let e = enc(word);
            let chars: Vec<String> = e.chars().map(|c| c.to_string()).collect();
            if chars.is_empty() {
                continue;
            }
            let mut acc = chars[0].clone();
            for ch in &chars[1..] {
                let merge = format!("{acc} {ch}");
                acc.push_str(ch);
                if have_merge.insert(merge.clone()) {
                    merges.push(merge);
                }
                if have.insert(acc.clone()) {
                    tokens.push(acc.clone());
                    types.push(1);
                }
            }
        }
        for t in [" world", "\n\n\n", "    ", "foo", " foo", "12345", "中", "中文", "éé", " é"] {
            let e = enc(t);
            if have.insert(e.clone()) {
                tokens.push(e);
                types.push(1);
            }
        }
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(65536);
        for a in 0..256 {
            for b in 0..256 {
                pairs.push((a, b));
            }
        }
        let mut rnd = JavaRandom::new(seed);
        let n = pairs.len();
        for i in (2..=n).rev() {
            let j = rnd.next_int_bound(i as i32) as usize;
            pairs.swap(i - 1, j);
        }
        for (a, b) in pairs {
            let merge = format!("{} {}", bc[a], bc[b]);
            let joined = format!("{}{}", bc[a], bc[b]);
            if !have_merge.insert(merge.clone()) {
                continue;
            }
            merges.push(merge);
            if have.insert(joined.clone()) {
                tokens.push(joined);
                types.push(1);
            }
        }
        let eot = tokens.len();
        for (t, ty) in [
            ("<|endoftext|>", 3),
            ("<|im_start|>", 3),
            ("<|im_end|>", 3),
            ("<think>", 4),
            ("</think>", 4),
            ("<unk>", 2),
            (SEP, 3),
            (USEP, 4),
            ("<|fim_prefix|>", 1),
            ("</s>", 1),
        ] {
            tokens.push(t.to_string());
            types.push(ty);
        }
        Bpe { tokens, types, merges, end_of_text: eot }
    }
}

fn bpe_vocab() -> Bpe {
    let seed = std::env::var("JLLM_GGUF_TOK_SEED")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(20240611);
    Bpe::build(seed)
}

fn jstr(s: &str) -> String {
    s.to_string()
}

fn base(model: &str, name: &str) -> GgufWriter {
    let mut w = GgufWriter::new();
    w.str("general.architecture", "llama")
        .str("general.name", name)
        .u32("llama.block_count", 32)
        .u32("llama.context_length", 4096)
        .u32("llama.embedding_length", 4096)
        .u32("llama.feed_forward_length", 11008)
        .u32("llama.attention.head_count", 32)
        .u32("llama.attention.head_count_kv", 32)
        .f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        .u32("llama.rope.dimension_count", 128)
        .str("tokenizer.ggml.model", model);
    w
}

fn write_bpe(dir: &Path, label: &str, pre: Option<&str>, add_bos: Option<bool>, name: Option<&str>) -> PathBuf {
    let bpe = bpe_vocab();
    let mut w = base("gpt2", name.unwrap_or(label));
    if let Some(pre) = pre {
        w.str("tokenizer.ggml.pre", pre);
    }
    w.strings("tokenizer.ggml.tokens", &bpe.tokens)
        .i32s("tokenizer.ggml.token_type", &bpe.types)
        .strings("tokenizer.ggml.merges", &bpe.merges)
        .u32("tokenizer.ggml.bos_token_id", bpe.end_of_text as u32)
        .u32("tokenizer.ggml.eos_token_id", bpe.end_of_text as u32);
    if let Some(b) = add_bos {
        w.bool("tokenizer.ggml.add_bos_token", b);
    }
    let p = dir.join(format!("synth-{label}.gguf"));
    w.write(&p).expect("write bpe gguf");
    p
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spm {
    Llama,
    Ties,
    Gemma,
    Phi3,
}

impl Spm {
    const ALL: [Spm; 4] = [Spm::Llama, Spm::Ties, Spm::Gemma, Spm::Phi3];
    fn ordinal(self) -> i64 {
        match self {
            Spm::Llama => 0,
            Spm::Ties => 1,
            Spm::Gemma => 2,
            Spm::Phi3 => 3,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Spm::Llama => "spm-llama",
            Spm::Ties => "spm-ties",
            Spm::Gemma => "spm-gemma",
            Spm::Phi3 => "spm-phi3",
        }
    }
    fn space_prefix(self) -> bool {
        !matches!(self, Spm::Gemma)
    }
    fn gemma(self) -> bool {
        self == Spm::Gemma
    }
    fn phi3(self) -> bool {
        self == Spm::Phi3
    }
}

fn score(kind: Spm, rnd: &mut JavaRandom, len: usize) -> f32 {
    let _ = len;
    match kind {
        Spm::Gemma => 0f32,
        Spm::Ties => -(rnd.next_int_bound(6) as f32),
        _ => -((rnd.next_int_bound(1_000_000) as f64 / 1000.0 + 1.0) as f32),
    }
}

fn write_spm(dir: &Path, kind: Spm, file_label: &str, add_bos: Option<bool>) -> PathBuf {
    let mut tokens: Vec<String> = Vec::new();
    let mut types: Vec<i32> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    let mut rnd = JavaRandom::new(kind.ordinal() * 1000 + 5);
    let (bos, eos, unk);
    if kind.gemma() {
        for (t, ty) in [("<pad>", 3), ("<eos>", 3), ("<bos>", 3), ("<unk>", 2)] {
            tokens.push(jstr(t));
            types.push(ty);
            scores.push(0f32);
        }
        bos = 2;
        eos = 1;
        unk = 3;
        for t in ["<start_of_turn>", "<end_of_turn>"] {
            tokens.push(jstr(t));
            types.push(USER_DEFINED as i32);
            scores.push(0f32);
        }
        for i in 1..=6 {
            tokens.push("\n".repeat(i));
            types.push(1);
            scores.push(0f32);
            if i >= 2 {
                tokens.push("\u{2581}".repeat(i));
                types.push(1);
                scores.push(0f32);
            }
        }
    } else if kind.phi3() {
        for (t, ty) in [
            ("<unk>", 3),
            ("<s>", 3),
            ("</s>", 4),
            ("<|endoftext|>", 3),
            ("<|user|>", 4),
            ("<|assistant|>", 4),
            ("<|system|>", 4),
            ("<|end|>", 4),
        ] {
            tokens.push(jstr(t));
            types.push(ty);
        }
        for _ in 0..8 {
            scores.push(-1000f32);
        }
        bos = 1;
        eos = 3;
        unk = 0;
    } else {
        for (t, ty) in [("<unk>", 2), ("<s>", 3), ("</s>", 3)] {
            tokens.push(jstr(t));
            types.push(ty);
            scores.push(0f32);
        }
        bos = 1;
        eos = 2;
        unk = 0;
    }
    let mut have: HashSet<String> = tokens.iter().cloned().collect();
    for b in 0..256 {
        let t = format!("<0x{b:02X}>");
        tokens.push(t.clone());
        types.push(6);
        scores.push(0f32);
        have.insert(t);
    }
    let singles = "abcdefghijklmnopqrstuvwxyz0123456789.,!?'\"-:;()/_<>|*=+\u{2581}ABCXYZ";
    let mut chars: Vec<String> = singles.chars().map(|c| c.to_string()).collect();
    chars.push("é".to_string());
    chars.push("中".to_string());
    if kind.gemma() {
        chars.push("\n".to_string());
    }
    for c in chars {
        if have.insert(c.clone()) {
            tokens.push(c);
            types.push(1);
            scores.push(score(kind, &mut rnd, 0));
        }
    }
    let mut alpha: Vec<String> = ('a'..='z').map(|c| c.to_string()).collect();
    for x in ["\u{2581}", ".", ",", "1", "2", "3"] {
        alpha.push(x.to_string());
    }
    let mut pieces: Vec<String> = Vec::new();
    for a in &alpha {
        for b in &alpha {
            pieces.push(format!("{a}{b}"));
        }
    }
    let mut next = pieces.clone();
    for _ in 0..3 {
        let mut longer: Vec<String> = Vec::new();
        for _ in 0..400 {
            let base = next[rnd.next_int_bound(next.len() as i32) as usize].clone();
            let t = format!("{base}{}", alpha[rnd.next_int_bound(alpha.len() as i32) as usize]);
            longer.push(if rnd.next_bool() {
                t
            } else {
                format!("{}{base}", alpha[rnd.next_int_bound(alpha.len() as i32) as usize])
            });
        }
        pieces.extend(longer.iter().cloned());
        next = longer;
    }
    for w in [
        "\u{2581}the", "\u{2581}and", "\u{2581}of", "ing", "tion", "\u{2581}hello", "\u{2581}world", "hello", "world",
        "\u{2581}a", "\u{2581}i", "\u{2581}it", "'s", "\u{2581}\u{2581}", "\u{2581}\u{2581}\u{2581}\u{2581}", "éé",
        "\u{2581}café", "<0x0A>x",
    ] {
        pieces.push(w.to_string());
        let chars: Vec<char> = w.chars().collect();
        for cut in 1..chars.len() {
            pieces.push(chars[..cut].iter().collect());
        }
    }
    for p in pieces {
        if have.insert(p.clone()) {
            let len = p.chars().count();
            tokens.push(p);
            types.push(1);
            scores.push(score(kind, &mut rnd, len));
        }
    }
    tokens.push(SEP.to_string());
    types.push(CONTROL as i32);
    scores.push(0f32);
    tokens.push(USEP.to_string());
    types.push(USER_DEFINED as i32);
    scores.push(0f32);
    let mut w = base("llama", if kind.phi3() { "Phi3" } else { kind.label() });
    w.str("tokenizer.ggml.pre", "default")
        .strings("tokenizer.ggml.tokens", &tokens)
        .f32s("tokenizer.ggml.scores", &scores)
        .i32s("tokenizer.ggml.token_type", &types)
        .u32("tokenizer.ggml.bos_token_id", bos)
        .u32("tokenizer.ggml.eos_token_id", eos)
        .u32("tokenizer.ggml.unknown_token_id", unk);
    if add_bos.is_some() || file_label == kind.label() {
        w.bool("tokenizer.ggml.add_bos_token", add_bos.unwrap_or(true));
    }
    w.bool("tokenizer.ggml.add_eos_token", false);
    if !kind.space_prefix() {
        w.bool("tokenizer.ggml.add_space_prefix", false);
    }
    let p = dir.join(format!("synth-{file_label}.gguf"));
    w.write(&p).expect("write spm gguf");
    p
}

// ------------------------------------------------------------------ corpus

fn randoms(n: usize, seed: i64) -> Vec<String> {
    let mut r = JavaRandom::new(seed);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut sb = String::new();
        let len = 1 + r.next_int_bound(if i % 7 == 0 { 40 } else { 12 });
        let pick = [
            r.next_int_bound(ALPHABETS.len() as i32) as usize,
            r.next_int_bound(ALPHABETS.len() as i32) as usize,
            r.next_int_bound(ALPHABETS.len() as i32) as usize,
        ];
        for _ in 0..len {
            let bound = if r.next_int_bound(4) == 0 { 3 } else { 2 };
            let which = pick[r.next_int_bound(bound) as usize];
            let a = ALPHABETS[which];
            let idx = r.next_int_bound(a.len() as i32) as usize;
            sb.push_str(a[idx]);
        }
        if !sb.contains("<|") {
            out.push(sb);
        }
    }
    let dense = "abcdefghijklmnopqrstuvwxyz abcde .,123";
    for _ in 0..n / 3 {
        let mut sb = String::new();
        let len = 1 + r.next_int_bound(60);
        for _ in 0..len {
            let idx = r.next_int_bound(dense.len() as i32) as usize;
            sb.push(dense.as_bytes()[idx] as char);
        }
        out.push(sb);
    }
    out
}

fn llama_undefined() -> Vec<(i32, i32)> {
    let text = include_str!("../../fixtures/tokenizer/llama-cpp-undefined.txt");
    let mut r = Vec::new();
    for line in text.split('\n') {
        if !line.trim().is_empty() && !line.starts_with('#') {
            let mut ab = line.trim().split('-');
            let a = i32::from_str_radix(ab.next().unwrap_or("0"), 16).unwrap_or(0);
            let b = i32::from_str_radix(ab.next().unwrap_or("0"), 16).unwrap_or(0);
            r.push((a, b));
        }
    }
    r
}

fn is_undefined(ranges: &[(i32, i32)], cp: i32) -> bool {
    let (mut lo, mut hi) = (0i32, ranges.len() as i32 - 1);
    while lo <= hi {
        let mid = ((lo + hi) >> 1) as usize;
        if cp < ranges[mid].0 {
            hi = mid as i32 - 1;
        } else if cp > ranges[mid].1 {
            lo = mid as i32 + 1;
        } else {
            return true;
        }
    }
    false
}

fn add_sweep(out: &mut Vec<String>, cp: u32, undefined: &[(i32, i32)], frozen: bool) {
    if (0xD800..=0xDFFF).contains(&cp) || cp == 0 {
        return;
    }
    let Some(ch) = char::from_u32(cp) else { return };
    let assigned = get_general_category(ch) != GeneralCategory::Unassigned;
    if (frozen || assigned) && is_undefined(undefined, cp as i32) {
        return;
    }
    let c = ch.to_string();
    out.push(format!("a{c}"));
    out.push(format!(" {c}b"));
    out.push(format!("{c}1"));
    out.push(format!("{c}{c} "));
}

fn sweep(from: u32, to: u32, step: u32, frozen: bool) -> Vec<String> {
    let mut out = Vec::new();
    let undefined = llama_undefined();
    let mut cp = from;
    while cp < to {
        add_sweep(&mut out, cp, &undefined, frozen);
        cp += step;
    }
    let step2 = (step / 8).max(1);
    let mut cp = 0xE0000u32;
    while cp < 0xE0200 {
        add_sweep(&mut out, cp, &undefined, frozen);
        cp += step2;
    }
    out
}

fn corpus(randoms_n: usize) -> Vec<String> {
    let mut c = hand_written();
    c.extend(randoms(randoms_n, 12345));
    c
}

// ------------------------------------------------------------------ running both tokenizers

fn split(ids: &[i32], sep_id: i32) -> Vec<Vec<i32>> {
    let mut out = Vec::new();
    let mut from = 0usize;
    for (i, &id) in ids.iter().enumerate() {
        if id == sep_id {
            out.push(ids[from..i].to_vec());
            from = i + 1;
        }
    }
    out.push(ids[from..].to_vec());
    out
}

fn joined(strings: &[String]) -> String {
    strings.join(SEP)
}

fn load(gguf: &Path) -> Result<Tokenizer, String> {
    let f = GgufFile::open(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
    GgufModel::tokenizer_of(&f).map_err(|e| e.to_string())
}

fn is_executable(p: &Path) -> bool {
    match std::fs::metadata(p) {
        Ok(m) => {
            if !m.is_file() {
                return false;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                m.permissions().mode() & 0o111 != 0
            }
            #[cfg(not(unix))]
            {
                true
            }
        }
        Err(_) => false,
    }
}

fn find_llama_tokenize() -> Option<String> {
    if let Ok(env) = std::env::var("LLAMA_TOKENIZE") {
        if !env.is_empty() && is_executable(Path::new(&env)) {
            return Some(env);
        }
    }
    if let Ok(path) = std::env::var("PATH") {
        for d in path.split(':') {
            let p = Path::new(d).join("llama-tokenize");
            if is_executable(&p) {
                return Some(p.to_string_lossy().into_owned());
            }
        }
    }
    let p = Path::new("/opt/homebrew/bin/llama-tokenize");
    if is_executable(p) { Some(p.to_string_lossy().into_owned()) } else { None }
}

fn llama_ids(exe: &str, gguf: &Path, text_file: &Path, bos: bool, parse_special: bool) -> Option<Vec<i32>> {
    let mut cmd = Command::new(exe);
    cmd.arg("-m").arg(gguf).args(["--ids", "--no-escape", "--log-disable", "-f"]).arg(text_file);
    if !bos {
        cmd.arg("--no-bos");
    }
    if !parse_special {
        cmd.arg("--no-parse-special");
    }
    cmd.stderr(std::process::Stdio::null());
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let mut s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !s.starts_with('[') || !s.ends_with(']') {
        return None;
    }
    s = s[1..s.len() - 1].trim().to_string();
    if s.is_empty() {
        return Some(Vec::new());
    }
    let mut ids = Vec::new();
    for x in s.split(',') {
        ids.push(x.trim().parse::<i32>().ok()?);
    }
    Some(ids)
}

#[derive(Clone)]
struct Case {
    label: String,
    file: PathBuf,
    sep: String,
}

impl Case {
    fn new(label: &str, file: PathBuf) -> Case {
        Case { label: label.to_string(), file, sep: SEP.to_string() }
    }
}

fn show(s: &str) -> String {
    let mut sb = String::from("\"");
    for ch in s.chars() {
        let cp = ch as u32;
        let cat = get_general_category(ch);
        if cp == 0x0a {
            sb.push_str("\\n");
        } else if cp == 0x0d {
            sb.push_str("\\r");
        } else if cp == 0x09 {
            sb.push_str("\\t");
        } else if cp < 32
            || cp == 127
            || (0x80..0xA1).contains(&cp)
            || (ch.is_whitespace() && cp != 0x20)
            || cp == 0xa0
            || cp == 0x200b
            || cp == 0xad
            || cp == 0xfeff
            || cat == GeneralCategory::Format
            || cat == GeneralCategory::NonspacingMark
        {
            sb.push_str(&format!("\\u{{{cp:04x}}}"));
        } else {
            sb.push(ch);
        }
    }
    sb.push('"');
    sb
}

fn write_all(dir: &Path) -> Result<Vec<Case>, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut cases = vec![Case::new("pre=(absent)", write_bpe(dir, "none", None, None, None))];
    for pre in jllm_tokenizer::gguf_tokenizer::known_pre() {
        let label = format!("pre={pre}");
        let file_label: String = "pre-".chars().chain(pre.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })).collect();
        let path = write_bpe(dir, &file_label, Some(&pre), None, None);
        cases.push(Case::new(&label, path));
    }
    for s in Spm::ALL {
        let path = write_spm(dir, s, s.label(), None);
        cases.push(Case::new(s.label(), path));
    }
    Ok(cases)
}

fn compare(
    exe: &str,
    c: &Case,
    all: &[String],
    tmp: &Path,
    show_max: usize,
    log: &mut String,
    parse: bool,
) -> Result<usize, String> {
    let tok = load(&c.file)?;
    let sep_text = if parse { c.sep.as_str() } else { USEP };
    let sep = tok.token_id(sep_text);
    let mut bad = 0usize;
    let filtered: Vec<String> = all.iter().filter(|x| !x.contains(sep_text)).cloned().collect();
    let mut from = 0usize;
    while from < filtered.len() {
        let end = filtered.len().min(from + CHUNK);
        let strings = &filtered[from..end];
        let text = tmp.join(format!("corpus-{}.txt", c.file.file_name().unwrap().to_string_lossy()));
        let body = strings.join(sep_text);
        std::fs::write(&text, body.as_bytes()).map_err(|e| e.to_string())?;
        let want = llama_ids(exe, &c.file, &text, false, parse);
        let Some(want) = want else {
            log.push_str(&format!("   llama-tokenize failed on {}\n", c.file.file_name().unwrap().to_string_lossy()));
            bad += strings.len();
            from = end;
            continue;
        };
        let w = split(&want, sep);
        let g = split(&tok.encode_with(&body, parse), sep);
        if w.len() != strings.len() || g.len() != strings.len() {
            log.push_str(&format!(
                "   separator count: llama.cpp {} ours {} expected {}\n",
                w.len(),
                g.len(),
                strings.len()
            ));
        }
        for i in 0..strings.len() {
            let a: &[i32] = if i < w.len() { &w[i] } else { &[] };
            let b: &[i32] = if i < g.len() { &g[i] } else { &[] };
            if a != b {
                if bad < show_max {
                    log.push_str(&format!(
                        "   {}{}\n      llama.cpp {}\n      ours      {}\n",
                        if parse { "" } else { "(no-parse) " },
                        show(&strings[i]),
                        java_int_array(a),
                        java_int_array(b)
                    ));
                }
                bad += 1;
            }
        }
        from = end;
    }
    Ok(bad)
}

fn check_bos(exe: &str, dir: &Path, log: &mut String) -> Result<usize, String> {
    struct Bos {
        label: &'static str,
        pre: Option<&'static str>,
        add_bos: Option<bool>,
        spm: Option<Spm>,
    }
    let cases = [
        Bos { label: "bos: llama-bpe, key absent", pre: Some("llama-bpe"), add_bos: None, spm: None },
        Bos { label: "bos: llama-bpe, add_bos_token=false", pre: Some("llama-bpe"), add_bos: Some(false), spm: None },
        Bos { label: "bos: tekken, key absent", pre: Some("tekken"), add_bos: None, spm: None },
        Bos { label: "bos: gpt-2, key absent", pre: Some("gpt-2"), add_bos: None, spm: None },
        Bos { label: "bos: gpt-2, add_bos_token=true", pre: Some("gpt-2"), add_bos: Some(true), spm: None },
        Bos { label: "bos: qwen2, key absent", pre: Some("qwen2"), add_bos: None, spm: None },
        Bos { label: "bos: chatglm-bpe, key absent", pre: Some("chatglm-bpe"), add_bos: None, spm: None },
        Bos { label: "bos: glm4, add_bos_token=true", pre: Some("glm4"), add_bos: Some(true), spm: None },
        Bos { label: "bos: (no pre), key absent", pre: None, add_bos: None, spm: None },
        Bos { label: "bos: spm-llama, key absent", pre: None, add_bos: None, spm: Some(Spm::Llama) },
        Bos { label: "bos: spm-llama, add_bos_token=false", pre: None, add_bos: Some(false), spm: Some(Spm::Llama) },
        Bos { label: "bos: spm-gemma, add_bos_token=true", pre: None, add_bos: Some(true), spm: Some(Spm::Gemma) },
        Bos { label: "bos: spm-phi3, key absent", pre: None, add_bos: None, spm: Some(Spm::Phi3) },
    ];
    let mut failed = 0usize;
    for b in cases {
        let file = format!("bos{}", java_hash_code(b.label).abs());
        let gguf = match b.spm {
            Some(s) => write_spm(dir, s, &file, b.add_bos),
            None => write_bpe(dir, &file, b.pre, b.add_bos, None),
        };
        let tok = load(&gguf)?;
        let mut bad = 0usize;
        for text in ["Hello world", "<|endoftext|>Hello", " x\n", ""] {
            let t = dir.join("bos.txt");
            std::fs::write(&t, text.as_bytes()).map_err(|e| e.to_string())?;
            let want = llama_ids(exe, &gguf, &t, true, true).unwrap_or_default();
            let body = tok.encode_with(text, true);
            let bos = tok.prompt_bos();
            let mut got = Vec::with_capacity(body.len() + 1);
            if bos >= 0 {
                got.push(bos);
            }
            got.extend_from_slice(&body);
            if want != got {
                bad += 1;
                log.push_str(&format!(
                    "   {} {}\n      llama.cpp {}\n      ours      {}\n",
                    b.label,
                    show(text),
                    java_int_array(&want),
                    java_int_array(&got)
                ));
            }
        }
        println!("{:<34} {}", b.label, if bad == 0 { "PASS".to_string() } else { format!("FAIL {bad} of 4") });
        if bad > 0 {
            failed += 1;
        }
        let _ = std::fs::remove_file(&gguf);
    }
    Ok(failed)
}

fn java_hash_code(s: &str) -> i32 {
    let mut h: i32 = 0;
    for u in s.encode_utf16() {
        h = h.wrapping_mul(31).wrapping_add(u as i32);
    }
    h
}

// ------------------------------------------------------------------ recorded ids (no llama.cpp needed)

fn recorded_cases(dir: &Path) -> Result<Vec<Case>, String> {
    let all = write_all(dir)?;
    let mut seen: IndexMap<String, Case> = IndexMap::new();
    for c in all {
        let key = if c.label.starts_with("pre=") || c.label == "pre=(absent)" {
            group_key(&c.label[4..])
        } else {
            c.label.clone()
        };
        if seen.contains_key(&key) {
            let _ = std::fs::remove_file(&c.file);
        } else {
            seen.insert(key, c);
        }
    }
    Ok(seen.into_values().collect())
}

fn group_key(pre: &str) -> String {
    let entry = if pre == "(absent)" { gguf_pre::get(None) } else { gguf_pre::get(Some(pre)) };
    match entry {
        Some(e) => format!("{:?}{}", e.regexes, e.ignore_merges),
        None => pre.to_string(),
    }
}

fn recorded_strings() -> Vec<String> {
    let mut c = corpus(RECORDED_RANDOMS);
    c.extend(sweep(0x20, 0x30000, 1999, true));
    c
}

fn record(dir: &Path, file: &Path) -> Result<(), String> {
    let Some(exe) = find_llama_tokenize() else {
        return Err("llama-tokenize is not installed".to_string());
    };
    let strings = recorded_strings();
    let tmp = dir.join(format!("rec-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let f = std::fs::File::create(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut out = GzEncoder::new(f, Compression::default());
    for c in recorded_cases(dir)? {
        let tok = load(&c.file)?;
        let text = tmp.join("t.txt");
        std::fs::write(&text, joined(&strings).as_bytes()).map_err(|e| e.to_string())?;
        let ids = llama_ids(&exe, &c.file, &text, false, true).ok_or_else(|| "llama-tokenize failed".to_string())?;
        let parts = split(&ids, tok.token_id(SEP));
        out.write_all(format!("@{}\n", c.label).as_bytes()).map_err(|e| e.to_string())?;
        for p in parts {
            let line: Vec<String> = p.iter().map(|x| x.to_string()).collect();
            out.write_all(format!("{}\n", line.join(" ")).as_bytes()).map_err(|e| e.to_string())?;
        }
    }
    out.finish().map_err(|e| e.to_string())?;
    Ok(())
}

/// Compares our ids with the stored ones; returns (passed, failed, stored vocabularies).
fn verify_recorded(file: &Path, tmp: &Path, log: &mut String) -> Result<(usize, usize, usize), String> {
    let strings = recorded_strings();
    let f = std::fs::File::open(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let mut r = BufReader::new(GzDecoder::new(f));
    let mut stored: IndexMap<String, Vec<Vec<i32>>> = IndexMap::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = r.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let l = line.trim_end_matches(['\n', '\r']);
        if let Some(label) = l.strip_prefix('@') {
            stored.insert(label.to_string(), Vec::new());
        } else {
            let ids: Vec<i32> = if l.trim().is_empty() {
                Vec::new()
            } else {
                l.trim().split(' ').map(|x| x.parse::<i32>().unwrap_or(0)).collect()
            };
            if let Some(last) = stored.last_mut() {
                last.1.push(ids);
            }
        }
    }
    let mut pass = 0usize;
    let mut fail = 0usize;
    for c in recorded_cases(tmp)? {
        let want = stored.get(&c.label);
        if want.is_none() {
            log.push_str(&format!("   no stored ids for {}\n", c.label));
            fail += strings.len();
            continue;
        }
        let want = want.unwrap();
        let tok = load(&c.file)?;
        let got = split(&tok.encode_with(&joined(&strings), true), tok.token_id(SEP));
        let mut bad = 0usize;
        for i in 0..strings.len() {
            if i < want.len() && i < got.len() && want[i] == got[i] {
                pass += 1;
            } else {
                fail += 1;
                if bad < 3 {
                    bad += 1;
                    let wa = if i < want.len() { java_int_array(&want[i]) } else { "?".to_string() };
                    let ga = if i < got.len() { java_int_array(&got[i]) } else { "?".to_string() };
                    log.push_str(&format!("   {} {}\n      llama.cpp {}\n      ours      {}\n", c.label, show(&strings[i]), wa, ga));
                }
            }
        }
        let _ = std::fs::remove_file(&c.file);
    }
    Ok((pass, fail, stored.len()))
}

// ------------------------------------------------------------------ main

fn stress(dir: &Path) -> Result<usize, String> {
    let inputs: Vec<String> = vec![
        "a".repeat(100_000),
        " ".repeat(100_000),
        "1".repeat(100_000),
        "ab ".repeat(30_000),
        "\n".repeat(100_000),
        "é".repeat(50_000),
        "中".repeat(50_000),
        "'s".repeat(30_000),
        " \n".repeat(40_000),
        "Aa".repeat(50_000),
        ".".repeat(100_000),
        "a\u{301}".repeat(40_000),
        "Hello, world! 123 ".repeat(8_000),
        "\u{1f600}".repeat(30_000),
        format!("{} {}", "a b".repeat(30_000), " ".repeat(50_000) + "x"),
    ];
    let failed = 0usize;
    for c in write_all(dir)? {
        if !(c.label.starts_with("pre=") || c.label.starts_with("spm")) {
            continue;
        }
        let tok = load(&c.file)?;
        let mut worst = 0u128;
        let mut worst_in = String::new();
        for input in &inputs {
            let t0 = std::time::Instant::now();
            let _ = tok.encode_with(input, true);
            let ms = t0.elapsed().as_millis();
            if ms > worst {
                worst = ms;
                let head: String = input.chars().take(6).collect();
                worst_in = show(&head);
            }
        }
        println!("{:<34} slowest {:>5} ms ({}...)", c.label, worst, worst_in);
        let _ = std::fs::remove_file(&c.file);
    }
    Ok(if failed == 0 { 0 } else { 1 })
}

struct CheckOpts {
    dir: Option<PathBuf>,
    sweep_step: u32,
    sweep_from: u32,
    sweep_to: u32,
    randoms: usize,
    only: Option<String>,
    external: Vec<PathBuf>,
    paragraphs: Option<PathBuf>,
    groups: bool,
    show: usize,
}

fn parse_int_decode(s: &str) -> i32 {
    let s = s.trim();
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i32::from_str_radix(h, 16).unwrap_or(0)
    } else if let Some(h) = s.strip_prefix('#') {
        i32::from_str_radix(h, 16).unwrap_or(0)
    } else {
        s.parse::<i32>().unwrap_or(0)
    }
}

fn check(args: &[String]) -> Result<usize, String> {
    let Some(exe) = find_llama_tokenize() else {
        println!("llama-tokenize is not installed (set LLAMA_TOKENIZE or put it on the PATH): skipped");
        return Ok(0);
    };
    let mut o = CheckOpts {
        dir: None,
        sweep_step: 61,
        sweep_from: 0x20,
        sweep_to: 0x30000,
        randoms: 1500,
        only: None,
        external: Vec::new(),
        paragraphs: None,
        groups: false,
        show: 4,
    };
    let mut i = 1;
    while i + 1 < args.len() {
        match args[i].as_str() {
            "--dir" => o.dir = Some(PathBuf::from(&args[i + 1])),
            "--randoms" => o.randoms = args[i + 1].parse().unwrap_or(1500),
            "--only" => o.only = Some(args[i + 1].clone()),
            "--gguf" => o.external.push(PathBuf::from(&args[i + 1])),
            "--groups" => o.groups = args[i + 1] == "true",
            "--paragraphs" => o.paragraphs = Some(PathBuf::from(&args[i + 1])),
            "--show" => o.show = args[i + 1].parse().unwrap_or(4),
            "--sweep" => o.sweep_step = args[i + 1].parse().unwrap_or(61),
            "--sweep-from" => o.sweep_from = parse_int_decode(&args[i + 1]) as u32,
            "--sweep-to" => o.sweep_to = parse_int_decode(&args[i + 1]) as u32,
            other => return Err(other.to_string()),
        }
        i += 2;
    }
    let work = o.dir.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("gguf-tok-check-{}", std::process::id())));
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    let mut strings = corpus(o.randoms);
    if o.sweep_step > 0 {
        strings.extend(sweep(o.sweep_from, o.sweep_to, o.sweep_step, false));
    }
    if let Some(dir) = &o.paragraphs {
        let mut files: Vec<PathBuf> = walk_md(dir);
        files.sort();
        for f in files {
            let text = std::fs::read_to_string(&f).map_err(|e| e.to_string())?;
            for para in text.split("\n\n") {
                strings.push(para.to_string());
            }
        }
    }
    println!("llama-tokenize: {exe}");
    println!("{} strings per vocabulary ({} hand-written, {} random)", strings.len(), hand_written().len(), o.randoms);
    let mut results: std::collections::BTreeMap<String, [usize; 2]> = std::collections::BTreeMap::new();
    let mut failed_vocabs = 0usize;
    let mut cases = if !o.external.is_empty() {
        Vec::new()
    } else if o.groups {
        recorded_cases(&work)?
    } else {
        write_all(&work)?
    };
    for f in &o.external {
        let sep = separator_of(f, &strings)?;
        cases.push(Case { label: f.file_name().unwrap().to_string_lossy().into_owned(), file: f.clone(), sep });
    }
    for c in &cases {
        if let Some(only) = &o.only {
            if !c.label.contains(only) {
                continue;
            }
        }
        let mut log = String::new();
        let mut bad = compare(&exe, c, &strings, &work, o.show, &mut log, true).unwrap_or(strings.len());
        let mut bad_raw = 0usize;
        let mut raw_total = 0usize;
        if o.external.is_empty() && c.label.starts_with("pre=") {
            bad_raw = compare(&exe, c, &strings, &work, o.show, &mut log, false).unwrap_or(strings.len());
            raw_total = strings.len();
        }
        bad += bad_raw;
        results.insert(c.label.clone(), [strings.len().saturating_sub(bad), bad]);
        println!(
            "{:<34} {} {}/{}{}",
            c.label,
            if bad == 0 { "PASS" } else { "FAIL" },
            strings.len().saturating_sub(bad - bad_raw),
            strings.len(),
            if raw_total == 0 { String::new() } else { format!("  no-parse-special {}/{}", raw_total - bad_raw, raw_total) }
        );
        if bad > 0 {
            failed_vocabs += 1;
            print!("{log}");
        }
        if o.external.is_empty() {
            let _ = std::fs::remove_file(&c.file);
        }
    }
    if !results.is_empty() {
        println!("{} of {} vocabularies pass", results.len() - failed_vocabs, results.len());
    }
    if o.external.is_empty() && (o.only.is_none() || "bos".contains(o.only.as_deref().unwrap_or(""))) {
        let mut log = String::new();
        let bos_failed = check_bos(&exe, &work, &mut log)?;
        print!("{log}");
        failed_vocabs += bos_failed;
    }
    if o.dir.is_none() {
        let _ = std::fs::remove_dir_all(&work);
    }
    Ok(if failed_vocabs == 0 { 0 } else { 1 })
}

fn walk_md(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk_md(&p));
            } else if p.to_string_lossy().ends_with(".md") {
                out.push(p);
            }
        }
    }
    out
}

fn separator_of(gguf: &Path, strings: &[String]) -> Result<String, String> {
    let f = GgufFile::open(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
    let tokens = f.strings("tokenizer.ggml.tokens").ok_or_else(|| format!("no tokens in {}", gguf.display()))?;
    let types = f.longs("tokenizer.ggml.token_type");
    for unique in [true, false] {
        for (i, t) in tokens.iter().enumerate() {
            let is_control = types.and_then(|ts| ts.get(i)).is_some_and(|&ty| ty == CONTROL);
            if is_control
                && t.len() >= 3
                && !t.contains("unused")
                && (!unique || !strings.iter().any(|x| x.contains(t.as_str())))
            {
                return Ok(t.clone());
            }
        }
    }
    Err(format!("no control token to separate the strings in {}", gguf.display()))
}

/// CLI of `GgufTokenizerLlamaCpp`.
pub fn main(args: &[String]) -> Result<i32, String> {
    let cmd = args.first().map(String::as_str).unwrap_or("check");
    match cmd {
        "gen" => {
            let dir = PathBuf::from(args.get(1).ok_or("gen DIR")?);
            let cases = write_all(&dir)?;
            std::fs::write(dir.join("corpus.txt"), joined(&corpus(2000)).as_bytes()).map_err(|e| e.to_string())?;
            println!("{} vocabularies and corpus.txt written to {}", cases.len(), dir.display());
            Ok(0)
        }
        "record" => {
            let file = PathBuf::from(args.get(1).ok_or("record FILE.gz")?);
            let dir = std::env::temp_dir().join(format!("gguf-tok-rec-{}", std::process::id()));
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            record(&dir, &file)?;
            println!("recorded {}", file.display());
            Ok(0)
        }
        "verify" => {
            let file = PathBuf::from(args.get(1).ok_or("verify FILE.gz")?);
            let tmp = std::env::temp_dir().join(format!("gguf-tok-ver-{}", std::process::id()));
            std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
            let mut log = String::new();
            let (pass, fail, stored) = verify_recorded(&file, &tmp, &mut log)?;
            print!("{log}");
            println!("{pass} of {} strings give the stored llama.cpp ids ({stored} vocabularies)", pass + fail);
            Ok(if fail == 0 { 0 } else { 1 })
        }
        "stress" => {
            let dir = PathBuf::from(args.get(1).ok_or("stress DIR")?);
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            stress(&dir).map(|c| c as i32)
        }
        "check" => check(args).map(|c| c as i32),
        other => Err(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_llama_cpp_ids_match_the_current_tokenizer() {
        let gz = Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures/tokenizer/synthetic-llama-cpp.txt.gz");
        assert!(gz.is_file(), "missing fixture {}", gz.display());
        let tmp = std::env::temp_dir().join(format!("gguf-tok-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let mut log = String::new();
        let (pass, fail, vocabularies) = verify_recorded(&gz, &tmp, &mut log).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(fail, 0, "{log}");
        assert_eq!(pass, 19691);
        assert_eq!(vocabularies, 29);
    }
}
