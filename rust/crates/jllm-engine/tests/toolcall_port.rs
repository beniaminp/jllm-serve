//! Port of `src/test/java/org/robomiri/jllm/ToolCallTest.java`: the tool-call automaton on its own, the vocabulary
//! masks, jump-forward, and constrained greedy decoding against a scripted fake model (`ScriptBackend`), with the
//! same inputs and assertions. The parts that need the Engine (speculation under the constraint, the real
//! Qwen3-0.6B run) belong to the engine and CPU packages and are not here.

#![allow(clippy::collapsible_if)]

mod common;

use common::*;
use jllm_base::Value;
use jllm_engine::sampling::{
    JsonConstraint, Sampler, SamplingParams, Schema, TokenConstraint, TokenTable, ToolCallConstraint, ToolCallSpec,
};
use jllm_tokenizer::Tokenizer;
use std::sync::Arc;

const TOOLS: &str = r#"[{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
  "parameters": {"type": "object", "properties": {
    "city": {"type": "string", "description": "City name"},
    "days": {"type": "integer", "minimum": 1, "maximum": 7},
    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
  "required": ["city"], "additionalProperties": false}}},
 {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string", "pattern": "^[^\\0]+$"},
    "lines": {"type": "array", "items": {"type": "integer"}},
    "encoding": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    "options": {"oneOf": [{"type": "object", "properties": {"a": {"type": "boolean"}}},
                          {"type": "object", "properties": {"b": {"type": "number"}}}]}},
  "required": ["path"]}}},
 {"type": "function", "function": {"name": "read"}}]"#;

fn spec() -> ToolCallSpec {
    let tools = jllm_base::json::parse(TOOLS).unwrap();
    ToolCallSpec::compile(tools.as_array().unwrap()).unwrap()
}

fn none() -> Arc<TokenTable> {
    TokenTable::empty()
}

/// Tool schemas are compiled leniently: unknown keywords are ignored, overlapping alternatives merged.
#[test]
fn lenient_schemas() {
    let s = r#"{"type":"object","properties":{"n":{"type":"integer","minimum":3},"x":{"oneOf":[{"type":"string","format":"date"},{"type":"string","pattern":"a+"}]},"t":{"type":"array","items":[{"type":"string"}]},"r":{"$ref":"http://x/y"}},"required":["n"]}"#;
    let v = jllm_base::json::parse(s).unwrap();
    let e = Schema::compile(&v).err().expect("strict compile rejects 'minimum'");
    assert!(e.to_string().contains("minimum"), "strict compile rejects unsupported keywords: {e}");
    let c = JsonConstraint::new(&Schema::compile_with(&v, true).unwrap(), none(), None);
    assert!(
        c.completes_with(r#"{"n": 1, "x": "zzz", "t": [1, "a"], "r": {"any": [true]}}"#)
            && !c.allows_text("{\"n\": 1.5")
            && !c.allows_text("{\"x\": 5")
            && !c.completes_with("{\"x\": \"a\"}"),
        "lenient compile: ignored keywords allow more, the rest is enforced (integer, string, required)"
    );
}

#[test]
fn automaton() {
    let spec = spec();
    let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>";
    let cases: Vec<(String, bool)> = vec![
        (format!("Sure, let me look.\n{call}"), true),
        (format!("{call}\n{}", call.replace("Paris", "Rome")), true),
        (format!("<think>maybe <tool_call>{{oops</think>\n\n{call}"), true), // a call while thinking is free text
        ("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\", \"lines\": [1, 2], \"encoding\": null, \"options\": {\"b\": 2.5}}}\n</tool_call>".into(), true),
        ("<tool_call>\n{\"name\": \"read\", \"arguments\": {\"anything\": [1]}}\n</tool_call>".into(), true),
        ("<tool_call>\n{\"name\": \"read\", \"arguments\": {}}\n</tool_call>".into(), true),
        ("<tool_call>\n{\"name\": \"get_time\"".into(), false), // unknown tool
        ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"days\": 3}}".into(), false), // city required
        ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": 5".into(), false), // type
        ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"x\", \"zip\": 1".into(), false), // closed
        ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"x\", \"unit\": \"kelvin\"".into(), false),
        ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"x\", \"days\": 2.5".into(), false),
        ("<tool_call>\n{\"name\":\"get_weather\"".into(), false), // the fixed envelope
        ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"x\"".into(), false), // canonical spacing
        ("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"x\"}} trailing".into(), false),
        ("<tool_call>\n{\"name\": \"read_file\", \"arguments\": []".into(), false), // arguments are an object
    ];
    for (text, want) in &cases {
        let tc = ToolCallConstraint::new(&spec, none(), false);
        let ok = if *want { tc.completes_with(text) } else { tc.allows_text(text) };
        assert_eq!(ok, *want, "tool-call automaton: {}", text.replace('\n', "\\n"));
    }
    let mut free = ToolCallConstraint::new(&spec, none(), false);
    free.accept_text("I'll check. <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa").unwrap();
    assert!(!free.relaxed() && !free.can_end(), "inside a call: strict, may not end");
    free.accept_text("ris\"}}\n</tool_call>").unwrap();
    assert!(free.relaxed() && free.can_end() && free.calls() == 1, "after the call: free text again, may end");
    assert!(
        ToolCallConstraint::new(&spec, none(), true).allows_text("<tool_call>{bad</think>")
            && ToolCallConstraint::new(&spec, none(), true).completes_with(&format!("thinking...</think>\n\n{call}")),
        "a prompt that opened <think>: free until </think>"
    );

    let req = spec.required(true);
    let r = ToolCallConstraint::new(&req, none(), false);
    assert!(
        !r.can_end()
            && !r.allows_text("Sure")
            && !r.allows_text(" <tool_call>")
            && r.allows_text("<tool_call>")
            && !r.allows_text("<think>")
            && r.forced_bytes(64).len() > 11,
        "tool_choice required: the output starts with the call tag"
    );
    let th = req.thinking(true);
    assert!(
        ToolCallConstraint::new(&th, none(), false).completes_with(&format!("<think>\nhm\n</think>\n\n{call}"))
            && !ToolCallConstraint::new(&th, none(), false).completes_with("<think>x</think>done"),
        "required with thinking: a think block, then the call"
    );
    let named = ToolCallConstraint::new(&spec.only("read_file").unwrap(), none(), false);
    let forced = String::from_utf8(named.forced_bytes(256)).unwrap();
    assert_eq!(
        forced, "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"",
        "named tool_choice: tag, name and the opening of the (non-empty) arguments are forced"
    );
    assert!(spec.only("nope").is_err(), "a named tool_choice must be one of the tools");

    // response_format next to tools: either calls or the JSON answer
    let ans = Schema::compile(&jllm_base::json::parse(r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#).unwrap()).unwrap();
    let both = spec.answer(Some(&ans));
    let mut a = ToolCallConstraint::new(&both, none(), false);
    assert!(
        !a.can_end()
            && a.completes_with("{\"answer\": \"42\"}")
            && a.completes_with(call)
            && a.completes_with(&format!("{call}\n{call}"))
            && !a.allows_text("Sure")
            && !a.allows_text(&format!("{call}text"))
            && !a.allows_text("{\"x\": 1}"),
        "tools + response_format: calls, or an answer matching the schema"
    );
    a.accept_text("{\"answer\": \"42\"}").unwrap();
    assert!(a.must_end(), "the JSON answer ends the output");
}

/// The trie walk computes exactly the tokens that feeding their bytes one by one accepts.
#[test]
fn masks_equal_per_token_checks() {
    let Some(table) = qwen3_table() else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let spec = spec();
    let prefixes = [
        "<tool_call>",
        "<tool_call>\n{\"name\": \"",
        "<tool_call>\n{\"name\": \"read",
        "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\", \"lines\": [1",
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"",
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"unit\": \"c",
    ];
    for pre in prefixes {
        let mut c = ToolCallConstraint::new(&spec, table.clone(), false);
        c.accept_text(pre).unwrap();
        let reference = c.duplicate();
        let (mut allowed, mut wrong) = (0, 0);
        for id in 0..table.len() as i32 {
            // after 300 checks allows() answers from the trie mask
            let via_mask = c.allows(id);
            let direct = table.bytes(id).is_some_and(|b| reference.allows_bytes(b));
            wrong += (via_mask != direct) as usize;
            allowed += direct as usize;
        }
        assert_eq!(wrong, 0, "trie mask equals per-token checks after {:?} ({allowed} tokens allowed)", pre.replace('\n', "\\n"));
    }
}

/// Jump-forward: the forced text, tokenized, accepted by the constraint; the last token is held back.
#[test]
fn jump_tokens() {
    let (Some(table), Some(tok)) = (qwen3_table(), qwen3_gguf()) else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let mut c = ToolCallConstraint::new(&spec(), table.clone(), false);
    assert!(c.jump(tok, 64).is_empty(), "free text: nothing forced");
    c.accept(tok.token_id("<tool_call>")).unwrap();
    let j = c.jump(tok, 64);
    let text = tok.decode(&j);
    assert!(
        j.len() >= 2 && "\n{\"name\": \"".starts_with(&text) && text.len() < "\n{\"name\": \"".len(),
        "after the tag: {} tokens of the forced head, the last one held back: {text:?}",
        j.len()
    );
    for &t in &j {
        assert!(c.allows(t), "forced token {t} is allowed");
        c.accept(t).unwrap();
    }
    c.accept_text(" \"get_weather\", \"arguments\": {\"city\": \"Paris\"}").unwrap();
    let tail = c.jump(tok, 64);
    assert!(
        tok.decode(&tail) == "}\n</tool_call>" && *tail.last().unwrap() == tok.token_id("</tool_call>"),
        "after the arguments: the closing text including </tool_call> (never extended) is forced: {tail:?}"
    );
    assert_eq!(c.jump(tok, 1).len(), 1, "at most max tokens");
    let n = ToolCallConstraint::new(&spec().only("get_weather").unwrap(), table, false);
    let all = n.jump(tok, 64);
    assert!(
        tok.decode(&all).starts_with("<tool_call>\n{\"name\": \"get_weather\", \"arguments\":") && all[0] == tok.token_id("<tool_call>"),
        "named tool_choice: the whole head is one jump: {:?}",
        tok.decode(&all)
    );
}

// ------------------------------------------------------------------ a scripted fake model

/// A model that wants to write `script`: at every position the longest vocabulary token that continues the script
/// from the text generated so far gets logit 10, a few unrelated tokens get 12 inside tool calls (the constraint
/// must mask them), everything else small deterministic noise; once the text left the script it prefers the
/// end-of-sequence token. Logits depend on the whole generated history, so a stale or wrongly fed position changes
/// the output.
struct Script<'a> {
    tok: &'a Tokenizer,
    table: Arc<TokenTable>,
    script: Vec<u8>,
    prompt_len: usize,
    vocab: usize,
    eos: i32,
    distract: Vec<i32>,
}

impl<'a> Script<'a> {
    fn new(tok: &'a Tokenizer, table: Arc<TokenTable>, script: &str, prompt_len: usize, eos: i32) -> Self {
        let first = |s: &str| tok.encode(s)[0];
        Script {
            tok,
            vocab: tok.vocab_size(),
            table,
            script: script.as_bytes().to_vec(),
            prompt_len,
            eos,
            // never valid inside a call: raw line breaks and tabs are neither JSON string content nor canonical spacing
            distract: vec![first("\n\n"), first(".\n"), first(":\n"), first("\t\t"), first("\r\n")],
        }
    }

    /// Logits for the position after `generated` tokens (the last processed token sits at `p`).
    fn logits(&self, generated: &[i32]) -> Vec<f32> {
        let p = (self.prompt_len + generated.len()) as i64 - 1;
        let out_bytes: Vec<u8> = generated.iter().flat_map(|&t| self.table.bytes(t).unwrap_or(&[]).to_vec()).collect();
        let mut out: Vec<f32> = (0..self.vocab as i64)
            .map(|t| ((((t.wrapping_mul(2_654_435_761)).wrapping_add(p * 40503)) & 1023) as f64 / 1024.0) as f32)
            .collect();
        let on_script = out_bytes.len() <= self.script.len() && self.script[..out_bytes.len()] == out_bytes[..];
        if !on_script || out_bytes.len() == self.script.len() {
            out[self.eos as usize] = 20.0;
            return out;
        }
        let mut best = -1i32;
        let mut best_len = 0;
        for t in 0..self.vocab.min(self.table.len()) {
            if let Some(b) = self.table.bytes(t as i32) {
                if b.len() > best_len && out_bytes.len() + b.len() <= self.script.len() && self.script[out_bytes.len()..out_bytes.len() + b.len()] == *b {
                    best = t as i32;
                    best_len = b.len();
                }
            }
        }
        out[best as usize] = 10.0;
        let g8 = String::from_utf8_lossy(&out_bytes);
        let in_call = match (g8.rfind("<tool_call>"), g8.rfind("</tool_call>")) {
            (Some(a), Some(b)) => a > b,
            (Some(_), None) => true,
            _ => false,
        };
        if in_call && p % 3 == 0 {
            out[self.distract[(p as usize) % self.distract.len()] as usize] = 12.0; // a token the constraint must mask
        }
        let _ = self.tok;
        out
    }
}

struct Run {
    text: String,
    tokens: Vec<i32>,
    finish: &'static str,
    forced: usize,
    passes: usize,
}

fn greedy(max: i32) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max, vec![]).unwrap()
}

/// The engine's loop for one sequence, as far as sampling is concerned: sample under the constraint, append,
/// jump-forward when the constraint forces tokens (they run through the model in the next single pass).
fn fake_run(
    tok: &Tokenizer,
    table: &Arc<TokenTable>,
    prompt: &[i32],
    script: &str,
    eos: i32,
    jump: bool,
    mut con: Option<Box<dyn TokenConstraint>>,
) -> Run {
    let model = Script::new(tok, table.clone(), script, prompt.len(), eos);
    let mut s = Sampler::new(greedy(200), model.vocab, prompt, None);
    let mut out_bytes: Vec<i32> = Vec::new();
    let (mut forced, mut passes) = (0, 1); // (the prefill is one pass)
    let mut finish = "length";
    let is_stop = |t: i32| t == eos;
    while out_bytes.len() < 200 {
        if jump {
            if let Some(c) = con.as_deref_mut() {
                let f = c.jump(tok, 64.min(200 - out_bytes.len()));
                if !f.is_empty() {
                    for &t in &f {
                        assert!(c.allows(t), "a forced token is allowed");
                        c.accept(t).unwrap();
                        s.accept(t);
                        out_bytes.push(t);
                        forced += 1;
                    }
                    continue;
                }
            }
        }
        let mut logits = model.logits(&out_bytes);
        passes += 1;
        let t = match con.as_deref_mut() {
            Some(c) => s.sample_constrained(&mut logits, c, &is_stop),
            None => s.sample(&mut logits),
        };
        if t < 0 {
            finish = "constraint";
            break;
        }
        if is_stop(t) {
            finish = "stop";
            break;
        }
        s.accept(t);
        out_bytes.push(t);
        if let Some(c) = con.as_deref_mut() {
            c.accept(t).unwrap();
            if c.must_end() {
                finish = "stop";
                break;
            }
        }
    }
    Run { text: tok.decode(&out_bytes), tokens: out_bytes, finish, forced, passes }
}

fn between(text: &str) -> &str {
    let a = text.find("<tool_call>").unwrap();
    let b = text[a..].find("</tool_call>").unwrap() + a;
    text[a + "<tool_call>".len()..b].trim()
}

/// The arguments against the two schemas (the subset the constraint enforces).
fn valid_args(name: &str, a: &Value) -> bool {
    let Value::Object(m) = a else { return false };
    match name {
        "get_weather" => {
            matches!(m.get("city"), Some(Value::Str(_)))
                && m.keys().all(|k| ["city", "days", "unit"].contains(&k.as_str()))
                && m.get("days").is_none_or(|d| matches!(d, Value::Long(_)))
                && m.get("unit").is_none_or(|u| matches!(u.as_str(), Some("celsius" | "fahrenheit")))
        }
        "read_file" => {
            matches!(m.get("path"), Some(Value::Str(_)))
                && m.get("lines").is_none_or(|l| l.as_array().is_some_and(|l| l.iter().all(|x| matches!(x, Value::Long(_)))))
        }
        _ => false,
    }
}

#[test]
fn fake_engine() {
    let (Some(table), Some(tok)) = (qwen3_table(), qwen3_gguf()) else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let eos = tok.token_id("<|im_end|>");
    let spec = spec();
    let con = |sp: &ToolCallSpec| -> Option<Box<dyn TokenConstraint>> { Some(Box::new(ToolCallConstraint::new(sp, table.clone(), false))) };
    let script = "Let me check the weather.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3, \"unit\": \"celsius\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main/java/Foo.java\", \"lines\": [1, 2, 3]}}\n</tool_call>";
    // the prompt shows an earlier call, so prompt lookup has drafts (partly for the wrong tool or arguments)
    let prompt = tok.encode("Earlier:\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\", \"days\": 2}}\n</tool_call>\nNow:\n");

    let plain = fake_run(tok, &table, &prompt, script, eos, false, con(&spec));
    assert!(
        plain.text == script && plain.finish == "stop",
        "constrained greedy writes the script despite masked distractions: {} tokens, {} passes: {:?}",
        plain.tokens.len(),
        plain.passes,
        plain.text
    );
    let unconstrained = fake_run(tok, &table, &prompt, script, eos, false, None);
    assert_ne!(unconstrained.text, script, "without the constraint the distractions win (sanity check)");

    let jump = fake_run(tok, &table, &prompt, script, eos, true, con(&spec));
    assert!(
        jump.text == script && jump.forced > 0 && jump.passes < plain.passes,
        "jump-forward: the same text, {} tokens forced, {} vs {} passes",
        jump.forced,
        jump.passes,
        plain.passes
    );

    // forced call: the scripted model wants prose first, the constraint starts with the call
    let req = spec.required(true);
    let forced = fake_run(tok, &table, &prompt, script, eos, true, con(&req));
    assert!(
        forced.text.starts_with("<tool_call>\n{\"name\": \"") && forced.forced >= 5,
        "tool_choice required: a call although the model wanted prose, the head jump-forwarded ({} tokens): {:?}",
        forced.forced,
        &forced.text[..forced.text.len().min(60)]
    );
    // a model that wants to call: required changes nothing but the forced head
    let direct = &script[script.find("<tool_call>").unwrap()..];
    let want = fake_run(tok, &table, &prompt, direct, eos, true, con(&req));
    assert!(
        want.text == direct && want.forced > 0,
        "tool_choice required, model calling anyway: the same text, {} tokens forced, {} passes",
        want.forced,
        want.passes
    );
    let obj = jllm_base::json::parse(between(&want.text)).unwrap();
    assert!(
        valid_args(obj.str("name", ""), obj.get("arguments").unwrap()),
        "the call parses: {}",
        jllm_base::json::write(&obj)
    );
}
