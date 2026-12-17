//! Port of `ToolCallCheck.java`: real-model check that speculation does not change constrained greedy output.
//!
//! `ToolCallCheck --backend metal --dir models --model Qwen/Qwen3-0.6B [--check-draft A,B] [--check-max 64]
//! [--check-rounds 1] [--check-table] [settings...]`. Modes: warm-up, off, ngram (prompt lookup) and one `draft <repo>`
//! per `--check-draft` item; the speculation modes use the engine's E5 `Speculator` / `DraftModel`.
#![allow(clippy::needless_range_loop)]
#![forbid(unsafe_code)]

use jllm_base::json;
use jllm_base::Settings;
use jllm_engine::engine::{ConstraintFactory, Decoding};
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::{SamplingParams, TokenTable, ToolCallConstraint, ToolCallSpec};
use jllm_engine::settings::SettingsExt;
use jllm_tokenizer::Message;
use std::collections::HashMap;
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

struct Scenario {
    name: &'static str,
    system: &'static str,
    user: &'static str,
}

const SCENARIOS: [Scenario; 2] = [
    Scenario {
        name: "weather",
        system: "You can call get_weather(city: string, days: integer, unit: \"celsius\" or \"fahrenheit\") by writing:\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {...}}\n</tool_call>",
        user: "What's the weather in Paris for the next 3 days, in celsius?",
    },
    Scenario {
        name: "read_file",
        system: "Tools: get_weather(city, days, unit), read_file(path, lines). Example calls:\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main/java/Foo.java\", \"lines\": [1, 2, 3]}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\", \"days\": 2, \"unit\": \"celsius\"}}\n</tool_call>",
        user: "Show me lines 1 to 5 of src/main/java/Bar.java",
    },
];

fn spec() -> ToolCallSpec {
    let tools = json::parse(TOOLS).expect("TOOLS json");
    ToolCallSpec::compile(tools.as_array().expect("array")).expect("compile tools")
}

fn greedy(max: usize) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max as i32, vec![]).expect("sampling params")
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn fmt_l(s: &str, w: usize) -> String {
    format!("{s:<w$}")
}

fn fmt_r(s: &str, w: usize) -> String {
    format!("{s:>w$}")
}

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    let mut rest: Vec<String> = Vec::new();
    let mut drafts: Vec<String> = Vec::new();
    let mut max = 64usize;
    let mut rounds = 1usize;
    let mut table_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--check-draft" => {
                i += 1;
                let v = args.get(i).ok_or((1, "--check-draft".to_string()))?;
                drafts.extend(v.split(',').map(|s| s.to_string()));
            }
            "--check-max" => {
                i += 1;
                max = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--check-max".to_string()))?;
            }
            "--check-rounds" => {
                i += 1;
                rounds = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--check-rounds".to_string()))?;
            }
            "--check-table" => table_out = true,
            other => rest.push(other.to_string()),
        }
        i += 1;
    }
    let mut modes: Vec<(String, Vec<String>)> = Vec::new();
    modes.push(("warm-up".into(), vec!["--engine.speculative".into(), "off".into()]));
    modes.push(("off".into(), vec!["--engine.speculative".into(), "off".into()]));
    modes.push(("ngram".into(), vec!["--engine.speculative".into(), "ngram".into()]));
    for d in &drafts {
        modes.push((
            format!("draft {d}"),
            vec!["--engine.speculative".into(), "draft".into(), "--engine.draft-model".into(), d.clone(), "--engine.draft-tokens".into(), "8".into()],
        ));
    }
    let mut reference: HashMap<String, Vec<i32>> = HashMap::new();
    let mut bad = 0usize;
    let spec_base = spec();
    for (mode_name, mode_args) in &modes {
        let mut a: Vec<String> = vec!["run".into()];
        a.extend(rest.iter().cloned());
        a.extend(mode_args.iter().cloned());
        let s = Settings::load(&a).map_err(|e| (1, e.to_string()))?;
        s.validate_all().map_err(|e| (1, e.to_string()))?;
        let hub = ModelLoader::hub(&s).map_err(|e| (1, e.to_string()))?;
        let repo = s.get("model.repo").map_err(|e| (1, e.to_string()))?.to_string();
        let l = ModelLoader::load(&s, &hub, &repo).map_err(|e| (1, e.to_string()))?;
        let engine = l.engine();
        let table = TokenTable::for_tokenizer(engine.tokenizer().as_ref());
        for sc in &SCENARIOS {
            let prompt = engine
                .render_chat(&[Message::new("system", sc.system), Message::new("user", sc.user)], false, None)
                .map_err(|e| (1, e.to_string()))?;
            for required in [false, true] {
                let sp = spec_base.required(required);
                for jump in [false, true] {
                    engine.set_jump_forward(jump);
                    let mut r = None;
                    let mut ms = vec![0f64; rounds];
                    if rounds > 1 {
                        let tbl = table.clone();
                        let spc = sp.clone();
                        let con: ConstraintFactory = Arc::new(move || Box::new(ToolCallConstraint::new(&spc, tbl.clone(), false)));
                        let d = Decoding { constraint: Some(con), ..Decoding::none() };
                        let _ = engine
                            .generate_choices(&prompt, &greedy(max), &d, 1, None, &|| false)
                            .map_err(|e| (1, e.to_string()))?;
                    }
                    for k in 0..rounds {
                        let tbl = table.clone();
                        let spc = sp.clone();
                        let con: ConstraintFactory = Arc::new(move || Box::new(ToolCallConstraint::new(&spc, tbl.clone(), false)));
                        let d = Decoding { constraint: Some(con), ..Decoding::none() };
                        let res = engine
                            .generate_choices(&prompt, &greedy(max), &d, 1, None, &|| false)
                            .map_err(|e| (1, e.to_string()))?;
                        let one = res.into_iter().next().expect("one completion");
                        ms[k] = one.stats.decode_ms;
                        r = Some(one);
                    }
                    let med = median(&mut ms);
                    let r = r.expect("result");
                    let key = format!("{}/required={required}/jump={jump}", sc.name);
                    let verdict;
                    if mode_name == "warm-up" {
                        continue;
                    } else if mode_name == "off" {
                        reference.insert(key.clone(), r.tokens.clone());
                        verdict = "reference";
                    } else if reference.get(&key).is_some_and(|refv| *refv == r.tokens) {
                        verdict = "identical";
                    } else {
                        verdict = "DIFFERENT";
                        bad += 1;
                    }
                    if table_out {
                        println!(
                            "| {} | {} | {} ({} forced) | {}/{} | {:.0} | {} |",
                            mode_name,
                            key,
                            r.tokens.len(),
                            r.stats.forced_tokens,
                            r.stats.accepted_tokens,
                            r.stats.drafted_tokens,
                            med,
                            verdict
                        );
                    } else {
                        let extra = if verdict == "DIFFERENT" { format!("{} vs the reference", json::write(&jllm_base::Value::Str(r.text.clone()))) } else { String::new() };
                        println!(
                            "{} {} {} {} tokens ({} forced) drafts {}/{} {} ms  {}",
                            fmt_l(mode_name, 34),
                            fmt_l(&key, 26),
                            fmt_l(verdict, 9),
                            fmt_r(&r.tokens.len().to_string(), 3),
                            fmt_r(&r.stats.forced_tokens.to_string(), 2),
                            fmt_r(&r.stats.accepted_tokens.to_string(), 2),
                            fmt_l(&r.stats.drafted_tokens.to_string(), 2),
                            fmt_r(&format!("{:.0}", med), 6),
                            extra
                        );
                    }
                }
            }
        }
    }
    if bad > 0 {
        println!("{bad} constrained greedy outputs differ with speculation on");
        return Err((1, String::new()));
    }
    if !table_out {
        println!("tool call check passed: constrained greedy output identical with and without speculation");
    }
    Ok(())
}
