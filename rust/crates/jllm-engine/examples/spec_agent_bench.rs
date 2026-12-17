//! Port of `SpecAgentBench.java`: speculative decoding on agent-like prompts (edit / tool / prose), greedy, one line
//! per scenario with the median decode speed, drafted / accepted counts and the md5 of the text.
//!
//! `spec_agent_bench [--rounds 3] [--max-tokens 192] [--file src/.../Foo.java] [settings...]`
#![allow(clippy::needless_range_loop)]
use jllm_base::Settings;
use jllm_engine::engine::Decoding;
use jllm_engine::loader::ModelLoader;
use jllm_engine::settings::SettingsExt;
use jllm_tokenizer::Message;
use std::path::PathBuf;

const TOOLS: &str = r#"# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "read_file", "description": "Read lines of a file in the workspace", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path relative to the workspace root"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}}
{"type": "function", "function": {"name": "search_code", "description": "Search the workspace for a regular expression", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "glob": {"type": "string", "description": "only files matching this glob"}, "max_results": {"type": "integer"}}, "required": ["pattern"]}}}
{"type": "function", "function": {"name": "run_tests", "description": "Run the project's tests", "parameters": {"type": "object", "properties": {"module": {"type": "string"}, "test_class": {"type": "string"}}, "required": []}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"#;

fn md5_prefix(text: &str) -> String {
    // Java MessageDigest("MD5") of the UTF-8 text; only the first 4 bytes (8 hex digits) are printed.
    // A small self-contained MD5 keeps this example free of an extra crate.
    let data = text.as_bytes();
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1,
        0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453,
        0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942,
        0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
        0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d,
        0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    ];
    let mut a0 = 0x67452301u32;
    let mut b0 = 0xefcdab89u32;
    let mut c0 = 0x98badcfeu32;
    let mut d0 = 0x10325476u32;
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = tmp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let bytes = [a0.to_le_bytes(), b0.to_le_bytes(), c0.to_le_bytes(), d0.to_le_bytes()];
    let mut s = String::new();
    for i in 0..4 {
        s.push_str(&format!("{:02x}", bytes[0][i]));
    }
    s
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    if let Err(e) = run() {
        eprintln!("spec_agent_bench: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut rounds = 3usize;
    let mut max_tokens = 192usize;
    let mut file = PathBuf::from("src/main/java/org/robomiri/jllm/engine/NgramIndex.java");
    let mut rest: Vec<String> = Vec::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--rounds" => {
                i += 1;
                rounds = args.get(i).and_then(|s| s.parse().ok()).ok_or("--rounds")?;
            }
            "--max-tokens" => {
                i += 1;
                max_tokens = args.get(i).and_then(|s| s.parse().ok()).ok_or("--max-tokens")?;
            }
            "--file" => {
                i += 1;
                file = PathBuf::from(args.get(i).ok_or("--file")?);
            }
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    if !rest.iter().any(|x| x == "--ctx" || x == "--backend.ctx") {
        rest.push("--ctx".into());
        rest.push("6144".into());
    }
    if !rest.iter().any(|x| x == "--temp" || x == "--temperature") {
        rest.push("--temp".into());
        rest.push("0".into());
    }
    let st = Settings::load(&rest).map_err(|e| e.to_string())?;
    let source = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let fname = file.file_name().map(|s| s.to_string_lossy()).unwrap_or_default();
    let names = ["edit", "tool", "prose"];
    let conversations: Vec<Vec<Message>> = vec![
        vec![
            Message::new("system", "You are a coding agent working in the user's repository. Answer with code only."),
            Message::new(
                "user",
                format!("Here is {fname}:\n\n```java\n{source}```\n\nRename the field `used` to `entries` everywhere and write the whole file out again."),
            ),
        ],
        vec![
            Message::new("system", TOOLS),
            Message::new(
                "user",
                "Open src/main/java/org/robomiri/jllm/engine/Speculator.java from line 120 to line 200, I want to see how the draft is verified.",
            ),
        ],
        vec![Message::new(
            "user",
            "Explain how a hash map resolves collisions, and compare open addressing with chaining: when would you pick each, and what does resizing cost? Answer in about 250 words.",
        )],
    ];
    let hub = ModelLoader::hub(&st).map_err(|e| e.to_string())?;
    let repo = st.get("model.repo").map_err(|e| e.to_string())?.to_string();
    let l = ModelLoader::load(&st, &hub, &repo).map_err(|e| e.to_string())?;
    let engine = l.engine();
    let p = st.sampling().map_err(|e| e.to_string())?.with_max_tokens(max_tokens as i32);
    println!(
        "SPEC model={} speculative={} backend={} ctx={} rounds={} max-tokens={}",
        repo,
        st.get("engine.speculative").map_err(|e| e.to_string())?,
        engine.model().name(),
        engine.model().context_length(),
        rounds,
        max_tokens
    );
    for (c, conv) in conversations.iter().enumerate() {
        let prompt = engine.render_chat(conv, false, None).map_err(|e| e.to_string())?;
        engine.generate_choices(&prompt, &p, &Decoding::none(), 1, None, &|| false).map_err(|e| e.to_string())?;
        let mut rate = vec![0f64; rounds];
        let mut last = None;
        for (r, slot) in rate.iter_mut().enumerate() {
            let res = engine
                .generate_choices(&prompt, &p, &Decoding::none(), 1, None, &|| false)
                .map_err(|e| e.to_string())?;
            let one = res.into_iter().next().expect("completion");
            *slot = one.stats.tok_per_sec();
            last = Some(one);
            let _ = r;
        }
        let med = median(&mut rate);
        let first = rate[0];
        let last_rate = rate[rounds - 1];
        let s = last.expect("result");
        println!(
            "SPEC scenario={} prompt={} generated={} decode_tok_s={:.1} (min {:.1} max {:.1}) drafted={} accepted={} md5={}",
            names[c],
            s.stats.prompt_tokens,
            s.stats.generated_tokens,
            med,
            first,
            last_rate,
            s.stats.drafted_tokens,
            s.stats.accepted_tokens,
            md5_prefix(&s.text)
        );
    }
    Ok(())
}
