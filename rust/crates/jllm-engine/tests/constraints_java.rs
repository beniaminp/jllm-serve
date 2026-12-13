//! Differential tests of the JSON-schema and tool-call constraints against Java 21 (fixtures
//! `rust/fixtures/sampling/{json_constraint,json_masks,toolcall,toolcall_masks,toolcall_families}.json`): byte
//! sequences accepted and rejected (with the length of the accepted prefix), forced bytes, and the allowed-token
//! masks over the Qwen3 GGUF vocabulary and over the vocabularies of the other families.

#![allow(clippy::collapsible_if)]

mod common;

use common::*;
use jllm_base::Value;
use jllm_engine::sampling::byte_constraint::ByteAutomaton;
use jllm_engine::sampling::{
    ByteConstraint, ByteFeed, JsonConstraint, JsonState, Schema, TokenConstraint, TokenTable, ToolCallConstraint, ToolCallSpec,
};
use std::sync::Arc;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The schema of a fixture entry (`null` = any, `"OBJ"` = any object).
fn schema_of(s: &Value) -> Schema {
    let text = s.str("schema", "\u{0}");
    let lenient = s.bool("lenient", false);
    match text {
        "\u{0}" => Schema::any(),
        "OBJ" => Schema::any_object(),
        t => Schema::compile_with(&jllm_base::json::parse(t).unwrap(), lenient).unwrap_or_else(|e| panic!("{}: {e}", s.str("name", ""))),
    }
}

fn json_constraint(s: &Value, schema: &Schema, table: Arc<TokenTable>) -> JsonConstraint {
    ByteConstraint::with_state(table, JsonState::start(schema, s.bool("canonical", false)), None)
}

#[test]
fn json_schema_accepts_and_rejects_like_java() {
    let fx = sampling_fixture("json_constraint.json");
    let mut checked = 0;
    let mut accepted_full = 0;
    for (si, s) in fx.list("schemas").unwrap().iter().enumerate() {
        let schema = schema_of(s);
        let name = s.str("name", "");
        for t in s.list("tests").unwrap() {
            let t = t.as_array().unwrap();
            let text = t[0].as_str().unwrap();
            let mut st = JsonState::start(&schema, s.bool("canonical", false));
            let mut n = 0;
            for &b in text.as_bytes() {
                if !st.feed(b) {
                    break;
                }
                n += 1;
            }
            let all = n == text.len();
            assert_eq!(n as i64, t[1].as_i64().unwrap(), "{name} (#{si}): accepted prefix of {text:?}");
            assert_eq!(all && st.can_end(), t[2].as_bool().unwrap(), "{name}: complete {text:?}");
            assert_eq!(all && st.done(), t[3].as_bool().unwrap(), "{name}: must_end {text:?}");
            checked += 1;
            accepted_full += (all && st.can_end()) as usize;
        }
        // forced bytes at cut points of the valid examples
        for f in s.list("forced").unwrap() {
            let f = f.as_array().unwrap();
            let pre = f[0].as_str().unwrap();
            let mut c = json_constraint(s, &schema, TokenTable::empty());
            c.accept_text(pre).unwrap();
            assert_eq!(hex(&c.forced_bytes(64)), f[1].as_str().unwrap(), "{name}: forced bytes after {pre:?}");
            assert_eq!(c.relaxed(), f[2].as_bool().unwrap(), "{name}: relaxed after {pre:?}");
        }
    }
    assert!(checked > 1500, "{checked}");
    assert!(accepted_full > 60, "valid examples must be accepted ({accepted_full})");
}

#[test]
fn schema_compile_errors_match_java() {
    let fx = sampling_fixture("json_constraint.json");
    for e in fx.list("errors").unwrap() {
        let text = e.str("schema", "");
        let v = jllm_base::json::parse(text).unwrap();
        for (mode, lenient) in [("strict", false), ("lenient", true)] {
            let want = e.str(mode, "");
            match Schema::compile_with(&v, lenient) {
                Ok(_) => assert_eq!(want, "ok", "{mode} compile of {text}"),
                Err(err) => assert_eq!(err.to_string(), want, "{mode} compile of {text}"),
            }
        }
    }
}

/// Java reports a `$ref` chain without content at the first use of the schema; Rust at compile time.
#[test]
fn ref_cycle_without_content_is_an_error() {
    let v = jllm_base::json::parse(r##"{"$ref":"#"}"##).unwrap();
    let e = Schema::compile(&v).err().expect("a cycle without content");
    assert_eq!(e.to_string(), "a $ref cycle without content");
    let v = jllm_base::json::parse(r##"{"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"}"##).unwrap();
    assert!(Schema::compile(&v).is_err());
}

fn brute(c: &impl AsAllows, table: &TokenTable) -> (usize, Vec<u64>) {
    let mut m = vec![0u64; table.len().div_ceil(64)];
    let mut n = 0;
    for id in 0..table.len() {
        if let Some(b) = table.bytes(id as i32) {
            if c.allows_bytes(b) {
                m[id >> 6] |= 1 << (id & 63);
                n += 1;
            }
        }
    }
    (n, m)
}

trait AsAllows {
    fn allows_bytes(&self, b: &[u8]) -> bool;
}

impl<S: ByteAutomaton> AsAllows for ByteConstraint<S> {
    fn allows_bytes(&self, b: &[u8]) -> bool {
        ByteConstraint::allows_bytes(self, b)
    }
}

fn mask_hash(m: &[u64]) -> String {
    let mut h = Fnv::new();
    for w in m {
        h.long(*w);
    }
    h.hex()
}

/// One mask entry of the fixtures against the Rust constraint `c` (in the state the entry describes).
fn check_mask_entry<S: ByteAutomaton + ByteFeed>(e: &Value, mut c: ByteConstraint<S>, table: &Arc<TokenTable>) {
    let label = e.str("label", "");
    let (count, mask) = brute(&c, table);
    assert_eq!(count as i64, e.num("count", -1), "{label}: allowed token count");
    assert_eq!(mask_hash(&mask), e.str("hash", ""), "{label}: mask hash");
    if let Some(ids) = e.get("ids") {
        let got: Vec<i32> = (0..table.len() as i32).filter(|&i| mask[i as usize >> 6] & (1 << (i & 63)) != 0).collect();
        assert_eq!(got, i32s(ids), "{label}: ids");
    }
    // the trie walk: same set, same number of nodes visited
    let mut t = vec![0u64; mask.len()];
    let visited = table.trie().allowed(c.automaton().clone(), &mut t);
    assert_eq!(t, mask, "{label}: trie walk equals the per-token check");
    assert_eq!(visited, e.num("nodes", -1), "{label}: trie nodes visited");
    // allowed_tokens(true) on a fresh copy, before any allows() call (budget 6000 nodes, at most 2048 tokens)
    let mut c2 = c.duplicate();
    let list = c2.allowed_tokens(true);
    assert_eq!(list.as_ref().map_or(-1, |l| l.len() as i64), e.num("list_len", -2), "{label}: allowed_tokens(true) length");
    if let Some(l) = list {
        let mut h = Fnv::new();
        for x in l.iter() {
            h.int(*x);
        }
        assert_eq!(h.hex(), e.str("list_hash", ""), "{label}: allowed_tokens(true) ids");
    }
    // allows() answers from the trie mask once 300 candidates were asked about
    // (a token without bytes is a special token: allowed only where the state allows them)
    let special = c.automaton().allows_special();
    let reference: Vec<bool> = (0..table.len() as i32).map(|i| table.bytes(i).map_or(special, |b| c.allows_bytes(b))).collect();
    let mut wrong = 0;
    for id in 0..table.len() as i32 {
        if c.allows(id) != reference[id as usize] {
            wrong += 1;
        }
    }
    assert_eq!(wrong, 0, "{label}: allows() through the lazy mask");
    assert_eq!(c.can_end(), e.bool("can_end", false), "{label}: can_end");
    assert_eq!(c.must_end(), e.bool("must_end", false), "{label}: must_end");
}

#[test]
fn json_masks_over_qwen3_match_java() {
    let Some(table) = qwen3_table() else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let masks = sampling_fixture("json_masks.json");
    let defs = sampling_fixture("json_constraint.json");
    assert_eq!(masks.num("vocab", 0) as usize, table.len());
    assert_eq!(masks.num("trie_nodes", 0) as usize, table.trie().node_count());
    let schemas = defs.list("schemas").unwrap();
    let mut n = 0;
    for e in masks.list("masks").unwrap() {
        let s = &schemas[e.num("schema", 0) as usize];
        let schema = schema_of(s);
        let mut c = json_constraint(s, &schema, table.clone());
        c.accept_text(e.str("prefix", "")).unwrap();
        check_mask_entry(e, c, &table);
        n += 1;
    }
    assert!(n >= 80, "{n}");
}

fn table_hash(t: &TokenTable) -> String {
    let mut h = Fnv::new();
    for i in 0..t.len() {
        h.int(i as i32);
        match t.bytes(i as i32) {
            None => h.int(-1),
            Some(b) => {
                h.int(b.len() as i32);
                for &x in b {
                    h.byte(x);
                }
            }
        }
    }
    h.hex()
}

#[test]
fn token_table_matches_java() {
    let Some(table) = qwen3_table() else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let fx = sampling_fixture("json_masks.json");
    assert_eq!(table_hash(&table), fx.str("table_hash", ""));
}

fn prefix_of(t: &str, n: usize) -> &str {
    let mut end = 0;
    for (i, c) in t.char_indices() {
        if i + c.len_utf8() > n {
            break;
        }
        end = i + c.len_utf8();
    }
    &t[..end]
}

fn spec_of(fx: &Value, variant: &str) -> ToolCallSpec {
    let tools = jllm_base::json::parse(fx.str("tools", "")).unwrap();
    let base = ToolCallSpec::compile(tools.as_array().unwrap()).unwrap();
    let answer = || Schema::compile(&jllm_base::json::parse(fx.str("answer", "")).unwrap()).unwrap();
    match variant {
        "auto" => base,
        "required" => base.required(true),
        "required_think" => base.required(true).thinking(true),
        "only_read_file" => base.only("read_file").unwrap(),
        "only_weather_think" => base.only("get_weather").unwrap().thinking(true),
        "answer" => base.answer(Some(&answer())),
        "answer_required" => base.answer(Some(&answer())).required(true),
        v => panic!("{v}"),
    }
}

#[test]
fn tool_call_automaton_matches_java() {
    let fx = sampling_fixture("toolcall.json");
    let mut checked = 0;
    let mut complete = 0;
    for run in fx.list("runs").unwrap() {
        let variant = run.str("variant", "");
        let think = run.bool("think", false);
        let spec = spec_of(&fx, variant);
        let forced = run.list("forced").unwrap();
        for (k, t) in run.list("tests").unwrap().iter().enumerate() {
            let t = t.as_array().unwrap();
            let text = t[0].as_str().unwrap();
            let c = ToolCallConstraint::new(&spec, TokenTable::empty(), think);
            let mut s = c.automaton().clone();
            let mut n = 0;
            for &b in text.as_bytes() {
                if !s.feed(b) {
                    break;
                }
                n += 1;
            }
            let all = n == text.len();
            let ctx = format!("{variant} think={think}: {text:?}");
            assert_eq!(n as i64, t[1].as_i64().unwrap(), "accepted prefix, {ctx}");
            assert_eq!(all && s.can_end(), t[2].as_bool().unwrap(), "complete, {ctx}");
            assert_eq!(all && s.done(), t[3].as_bool().unwrap(), "must_end, {ctx}");
            assert_eq!(s.calls() as i64, t[4].as_i64().unwrap(), "calls, {ctx}");
            assert_eq!(s.relaxed(), t[5].as_bool().unwrap(), "relaxed, {ctx}");
            let mut c = ToolCallConstraint::new(&spec, TokenTable::empty(), think);
            c.accept_text(prefix_of(text, n)).unwrap();
            assert_eq!(hex(&c.forced_bytes(256)), forced[k].as_str().unwrap(), "forced bytes, {ctx}");
            checked += 1;
            complete += (all && s.can_end()) as usize;
        }
    }
    assert!(checked > 700, "{checked}");
    assert!(complete > 40, "{complete}");
}

#[test]
fn tool_call_masks_and_jumps_over_qwen3_match_java() {
    let (Some(table), Some(tok)) = (qwen3_table(), qwen3_gguf()) else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let fx = sampling_fixture("toolcall_masks.json");
    let tc = sampling_fixture("toolcall.json");
    assert_eq!(fx.str("table_hash", ""), table_hash(&table));
    for e in fx.list("masks").unwrap() {
        let spec = spec_of(&tc, e.str("variant", ""));
        let mut c = ToolCallConstraint::new(&spec, table.clone(), false);
        c.accept_text(e.str("prefix", "")).unwrap();
        assert_eq!(hex(&c.forced_bytes(256)), e.str("forced", ""), "{}: forced bytes", e.str("label", ""));
        assert_eq!(c.jump(tok, 64), i32s(e.get("jump").unwrap()), "{}: jump-forward tokens", e.str("label", ""));
        check_mask_entry(e, c, &table);
    }
    // canonical JSON (tool arguments): jump-forward
    let bench = Schema::compile(&jllm_base::json::parse(&bench_text()).unwrap()).unwrap();
    for j in fx.list("json_jumps").unwrap() {
        let mut c = JsonConstraint::new_canonical(&bench, table.clone(), None);
        c.accept_text(j.str("prefix", "")).unwrap();
        let label = format!("canonical JSON after {:?}", j.str("prefix", ""));
        assert_eq!(hex(&c.forced_bytes(256)), j.str("forced", ""), "{label}: forced");
        assert_eq!(c.jump(tok, 64), i32s(j.get("jump").unwrap()), "{label}: jump");
        assert_eq!(c.jump(tok, 2), i32s(j.get("max2").unwrap()), "{label}: jump(2)");
    }
}

fn bench_text() -> String {
    r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"line":{"type":"integer"},"overwrite":{"type":"boolean"},"mode":{"enum":["append","replace"]}},"required":["path","content"],"additionalProperties":false}"#.to_string()
}

#[test]
fn tool_call_masks_over_every_family_match_java() {
    let fx = sampling_fixture("toolcall_families.json");
    let tc = sampling_fixture("toolcall.json");
    let spec = spec_of(&tc, "auto");
    let bench = Schema::compile(&jllm_base::json::parse(&bench_text()).unwrap()).unwrap();
    let mut done = 0;
    for f in fx.list("families").unwrap() {
        let name = f.str("name", "");
        let Some(tok) = hf_tokenizer(name) else {
            skip(&format!("tokenizer {name} not downloaded"));
            continue;
        };
        let table = TokenTable::for_tokenizer(&tok);
        assert_eq!(table.len() as i64, f.num("vocab", 0), "{name}: vocabulary size");
        assert_eq!(table_hash(&table), f.str("table_hash", ""), "{name}: token bytes");
        assert_eq!(table.trie().node_count() as i64, f.num("trie_nodes", 0), "{name}: trie nodes");
        for m in f.list("masks").unwrap() {
            let mut c = ToolCallConstraint::new(&spec, table.clone(), false);
            c.accept_text(m.str("prefix", "")).unwrap();
            let (n, mask) = brute(&c, &table);
            assert_eq!(n as i64, m.num("count", 0), "{name}: mask size after {:?}", m.str("prefix", ""));
            assert_eq!(mask_hash(&mask), m.str("hash", ""), "{name}: mask after {:?}", m.str("prefix", ""));
            let mut t = vec![0u64; mask.len()];
            table.trie().allowed(c.automaton().clone(), &mut t);
            assert_eq!(t, mask, "{name}: trie walk after {:?}", m.str("prefix", ""));
            assert_eq!(c.jump(&tok, 64), i32s(m.get("jump").unwrap()), "{name}: jump after {:?}", m.str("prefix", ""));
        }
        let mut jc = JsonConstraint::new(&bench, table.clone(), None);
        jc.accept_text("{\"path\": \"a\", ").unwrap();
        let (n, mask) = brute(&jc, &table);
        assert_eq!(n as i64, f.num("json_count", 0), "{name}: JSON mask size");
        assert_eq!(mask_hash(&mask), f.str("json_hash", ""), "{name}: JSON mask");
        done += 1;
    }
    eprintln!("{done} families checked");
}
