//! Port of `tokenizer/GgufPre.java`.
//!
//! The `tokenizer.ggml.pre` values a byte-level BPE GGUF can name, with what llama.cpp does for each
//! (`llama_vocab::impl::load` and `llm_tokenizer_bpe`): the list of regular expressions the text is cut with, one
//! after the other (each one splits the pieces the previous one left, matches and the text between them both kept: a
//! Hugging Face `Sequence` of `Split` pre-tokenizers with the `Isolated` behavior), and the flags `ignore_merges` (a
//! piece that is a token as a whole is not merged) and the default of `add_bos_token`.
//!
//! The patterns are those of llama.cpp b11669, character for character ([`Entry::regexes`]); [`java_regex`] applies the
//! few changes that make `java.util.regex` (and so [`crate::jregex`]) do what llama.cpp's C++ implementation does:
//!
//! * llama.cpp's `\p{Lu}`, `\p{Ll}`, `\p{Lt}`, `\p{Lm}`, `\p{Lo}` are all "any letter" there (`k_ucat_enum`), so they
//!   become `\p{L}`;
//! * a regex without a Unicode category runs on `std::wregex`, where every non-ASCII whitespace character was replaced
//!   by U+000B before matching: it is matched by `\s` but by no character class, so `&&[^\s]` is added to the
//!   non-ASCII classes of such patterns (DeepSeek's CJK ranges contain U+3000, U+2000...);
//! * `$` (ECMAScript: end of the piece, never "before a final line terminator") becomes `\z`;
//! * the look-ahead groups `((?=[\p{L}])([^a-z]))` of the GPT-4o / Tekken patterns, which would recurse once per letter
//!   in `java.util.regex`, become the same set as one class `[\p{L}&&[^a-z]]`.

use std::collections::BTreeSet;

/// One `tokenizer.ggml.pre` value: its regexes and flags.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    /// The expressions as llama.cpp has them.
    pub regexes: &'static [&'static str],
    pub ignore_merges: bool,
    pub add_bos: bool,
}

impl Entry {
    /// The regexes as `java.util.regex` sources.
    pub fn java_regexes(&self) -> Vec<String> {
        self.regexes.iter().map(|r| java_regex(r)).collect()
    }
}

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_LLAMA3 (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const LLAMA3: &[&str] = &[
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_JAIS2 (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const JAIS2: &[&str] = &[
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s{512}(?!\\S)|\\s{256}(?!\\S)|\\s{128}(?!\\S)|\\s{64}(?!\\S)|\\s{32}(?!\\S)|\\s{16}(?!\\S)|\\s{8}(?!\\S)|\\s{4}(?!\\S)|\\s{1,2}(?!\\S)|\\s{1}",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const DEEPSEEK_LLM: &[&str] = &[
    "[\r\n]",
    "\\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
    "\\s?[!-/:-~！-／：-～‘-‟　-。]+",
    "\\s+$",
    "[一-龥ࠀ-一가-퟿]+",
    "\\p{N}+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const DEEPSEEK3_LLM: &[&str] = &[
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_SPARK2_5 (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const SPARK2_5: &[&str] = &[
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+",
    "\\p{N}",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_YOUTU (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const YOUTU: &[&str] = &[
    "[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+",
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_CODER (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const DEEPSEEK_CODER: &[&str] = &[
    "[\r\n]",
    "\\s?\\p{L}+",
    "\\s?\\p{P}+",
    "[一-龥ࠀ-一가-퟿]+",
    "\\p{N}",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_FALCON (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const FALCON: &[&str] = &[
    "[\\p{P}\\$\\+<=>\\^~\\|`]+",
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
    "[0-9][0-9][0-9]",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_STARCODER (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const STARCODER: &[&str] = &[
    "\\p{N}",
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT2 (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const GPT2: &[&str] = &[
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_STABLELM2 (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const STABLELM2: &[&str] = &[
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const QWEN35: &[&str] = &[
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_PORO (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const PORO: &[&str] = &[
    " ?[^(\\s|.,!?…。，、।۔،)]+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_VIKING (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const VIKING: &[&str] = &[
    " ?[^(\\s|.,!?…。，、।۔،)]+",
    "\\p{N}",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const TEKKEN: &[&str] = &[
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const GPT4O: &[&str] = &[
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_GRANITE_EMB_MULTI (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const GRANITE_EMB_MULTI: &[&str] = &[
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_BAILINGMOE (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const BAILINGMOE: &[&str] = &[
    "'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_SEED_CODER (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const SEED_CODER: &[&str] = &[
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\\r\\n]+|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_UFAKZEKA (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const UFAKZEKA: &[&str] = &[
    "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_LAGUNA (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const LAGUNA: &[&str] = &[
    "[^\\n]+|[\\n]+",
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_MINICPM5 (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const MINICPM5: &[&str] = &[
    "\\p{N}{1,3}",
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp LLAMA_VOCAB_PRE_TYPE_K2_HORIZON (llm_tokenizer_bpe::regex_exprs), copied verbatim.
const K2_HORIZON: &[&str] = &[
    "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp's default pre-tokenizer: used when `tokenizer.ggml.pre` is absent or `"default"` (GPT-NeoX).
const DEFAULT: &[&str] = &[
    "[\\p{P}\\$\\+<=>\\^~\\|]+",
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
    "\\p{N}+",
    "[0-9][0-9][0-9]",
];

/// `(names, regexes, ignore_merges, add_bos)` of every pre-tokenizer value, in the order of `GgufPre`'s static block.
type Row = (&'static [&'static str], &'static [&'static str], bool, bool);

const TABLE: &[Row] = &[
    // the Llama 3 family: ignore_merges; the BOS is added unless the file says otherwise
    (&["llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "midm-2.0", "lfm2", "jina-v5-nano"], LLAMA3, true, true),
    (&["dbrx", "smaug-bpe", "chatglm-bpe"], LLAMA3, false, false),
    (&["glm4", "glm5"], LLAMA3, true, false),
    (&["jais-2"], JAIS2, false, false),
    (&["deepseek-llm"], DEEPSEEK_LLM, false, false),
    (&["deepseek-coder"], DEEPSEEK_CODER, false, false),
    (&["deepseek-v3", "hunyuan-dense", "hy_v4", "joyai-llm"], DEEPSEEK3_LLM, false, false),
    (&["spark2_5"], SPARK2_5, false, false),
    (&["youtu"], YOUTU, true, false),
    (&["falcon"], FALCON, false, false),
    (
        &[
            "mpt", "gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de", "a.x-4.0", "mellum", "modern-bert",
            "jina-v1-en", "jina-v2-code", "roberta-bpe", "olmo", "jais", "trillion", "granite-docling", "exaone4",
        ],
        GPT2,
        false,
        false,
    ),
    (
        &["starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b", "mellum2"],
        STARCODER,
        false,
        false,
    ),
    (
        &["qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "stablelm2", "megrez", "hunyuan", "solar-open", "grok-2"],
        STABLELM2,
        false,
        false,
    ),
    (&["qwen35"], QWEN35, false, false),
    (&["poro-chat", "bloom", "gpt3-finnish"], PORO, false, false),
    (&["viking"], VIKING, false, false),
    (&["tekken"], TEKKEN, true, true),
    (&["gpt-4o", "llama4", "kanana2", "talkie", "minimax-m2"], GPT4O, false, false),
    (&["granite-embed-multi-97m"], GRANITE_EMB_MULTI, true, false),
    (&["bailingmoe", "bailingmoe2", "llada-moe"], BAILINGMOE, false, false),
    (&["seed-coder"], SEED_CODER, false, false),
    (&["ufakzeka"], UFAKZEKA, false, false),
    (&["laguna"], LAGUNA, false, false),
    (&["minicpm5"], MINICPM5, true, false),
    (&["k2-horizon"], K2_HORIZON, false, false),
];

/// The entry for a `tokenizer.ggml.pre` value; `None`/empty/`"default"` is llama.cpp's default; `None` if unknown.
pub fn get(pre: Option<&str>) -> Option<Entry> {
    match pre {
        None | Some("") | Some("default") => {
            Some(Entry { name: "default".into(), regexes: DEFAULT, ignore_merges: false, add_bos: false })
        }
        Some(name) => TABLE.iter().find(|(names, ..)| names.contains(&name)).map(|&(_, regexes, ignore_merges, add_bos)| Entry {
            name: name.to_string(),
            regexes,
            ignore_merges,
            add_bos,
        }),
    }
}

/// Every supported `tokenizer.ggml.pre` value, sorted, plus `default`.
pub fn names() -> BTreeSet<String> {
    let mut s: BTreeSet<String> = TABLE.iter().flat_map(|(names, ..)| names.iter().map(|n| n.to_string())).collect();
    s.insert("default".into());
    s
}

const CASED_CLASSES: [&str; 5] = ["\\p{Lu}", "\\p{Ll}", "\\p{Lt}", "\\p{Lm}", "\\p{Lo}"];

/// The `java.util.regex` source that splits like llama.cpp's implementation of `raw`; see the module comment.
pub fn java_regex(raw: &str) -> String {
    let mut r = raw.to_string();
    for c in CASED_CLASSES {
        r = r.replace(c, "\\p{L}");
    }
    let categories = raw.contains("\\p{");
    if !categories {
        r = exclude_whitespace_from_classes(&r);
    }
    if r.ends_with('$') && !r.ends_with("\\$") {
        r.pop();
        r.push_str("\\z");
    }
    r = r.replace("(?:\\p{L}|\\p{M}|\\u200C|\\u200D)+", "[\\p{L}\\p{M}\\u200C\\u200D]+");
    r.replace("((?=[\\p{L}])([^a-z]))", "[\\p{L}&&[^a-z]]")
        .replace("((?=[\\p{L}])([^A-Z]))", "[\\p{L}&&[^A-Z]]")
        .replace("((?=[\\p{L}\\p{M}])([^a-z]))", "[\\p{L}\\p{M}&&[^a-z]]")
        .replace("((?=[\\p{L}\\p{M}])([^A-Z]))", "[\\p{L}\\p{M}&&[^A-Z]]")
}

/// Adds `&&[^\s]` to every positive character class that lists a non-ASCII character.
fn exclude_whitespace_from_classes(r: &str) -> String {
    let c: Vec<char> = r.chars().collect();
    let mut out = String::with_capacity(r.len() + 16);
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch == '\\' {
            out.push(ch);
            if i + 1 < c.len() {
                i += 1;
                out.push(c[i]);
            }
        } else if ch == '[' {
            let mut j = i + 1;
            let negated = j < c.len() && c[j] == '^';
            let mut non_ascii = false;
            while j < c.len() && c[j] != ']' {
                if c[j] == '\\' {
                    j += 1;
                } else if c[j] as u32 > 127 {
                    non_ascii = true;
                }
                j += 1;
            }
            let end = j.min(c.len());
            out.extend(&c[i..end]);
            if non_ascii && !negated {
                out.push_str("&&[^\\s]");
            }
            i = j.saturating_sub(1);
        } else {
            out.push(ch);
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jregex::JavaRegex;

    #[test]
    fn every_pattern_compiles() {
        for name in names() {
            let e = get(Some(&name)).unwrap();
            for r in e.java_regexes() {
                JavaRegex::new(&r).unwrap_or_else(|err| panic!("{name}: {err}"));
            }
        }
    }

    #[test]
    fn table_has_the_known_values() {
        let known = names();
        for p in [
            "llama-bpe", "llama3", "qwen2", "gpt-2", "default", "deepseek-llm", "deepseek-coder", "deepseek-v3", "chatglm-bpe", "glm4", "olmo",
            "smollm", "stablelm2", "exaone", "exaone4", "command-r", "starcoder", "refact", "mpt", "falcon", "tekken", "qwen35", "phi-2",
        ] {
            assert!(known.contains(p), "{p}");
        }
        assert!(!known.contains("granite") && !known.contains("no-such-pre"));
        assert!(get(Some("no-such-pre")).is_none());
    }

    #[test]
    fn translations() {
        assert_eq!(java_regex("\\s+$"), "\\s+\\z");
        assert_eq!(java_regex("a\\$"), "a\\$");
        assert_eq!(java_regex("[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*"), "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}&&[^a-z]]*");
        assert_eq!(java_regex("[a-zÀ-Ö]+"), "[a-zÀ-Ö&&[^\\s]]+");
        assert_eq!(java_regex("\\p{Lu}\\p{Ll}"), "\\p{L}\\p{L}");
    }
}
