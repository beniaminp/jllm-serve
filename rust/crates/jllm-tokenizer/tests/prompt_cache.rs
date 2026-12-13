//! Port of `PromptCacheTest`: rendering a conversation through the cache gives exactly the ids of a full render, for
//! every template that works with the Qwen3 vocabulary, for conversations that grow turn by turn, are edited in the
//! middle, run side by side, with a cache small enough to evict, and with added tokens that swallow whitespace.
//! (Needs the Qwen3 GGUF vocabulary; the Java test used its tokenizer.json.) A small xorshift stands in for
//! `java.util.Random`: the property is exactness, not particular conversations.

mod common;

use jllm_tokenizer::chat_template::{ChatTemplate, Format, Message};
use jllm_tokenizer::{PromptCache, Tokenizer};

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

const WORDS: &[&str] = &["hello", " world", "\n", "\n\n", "  ", " ", "\t", "def f(x):\n    return x", "<|im_start|>", "<|im_end|>", "<think>",
    "</think>", "<tool_response>", "</tool_response>", "<tool_call>", "{\"a\": 1}", "é", "日本語", "🙂", "<|endoftext|>", "[INST]", "<s>", "<|user|>",
    "<|end|>", "<｜User｜>", "  indented", "x", ".", ",", "'s", "123", " 4567", "\r\n", "<start_of_turn>", "<|eot_id|>"];

fn text(r: &mut Rng, words: usize) -> String {
    (0..words).map(|_| WORDS[r.next(WORDS.len())]).collect()
}

fn conversation(r: &mut Rng, f: &Format, turns: usize) -> Vec<Message> {
    let tools = f.name().starts_with("chatml");
    let mut m = Vec::new();
    if r.next(2) == 0 {
        let n = 1 + r.next(30);
        m.push(Message::new("system", text(r, n)));
    }
    for _ in 0..turns {
        let n = r.next(40);
        m.push(Message::new("user", text(r, n)));
        let n = r.next(40);
        let mut answer = text(r, n);
        if f.name() == "chatml-qwen3" && r.next(3) == 0 {
            answer = format!("<think>\n{}\n</think>\n\n{answer}", text(r, 5));
        }
        if tools && r.next(3) == 0 {
            m.push(Message::new("assistant", "<tool_call>\n{\"name\": \"f\"}\n</tool_call>"));
            for _ in 0..1 + r.next(2) {
                let n = r.next(20);
                m.push(Message::new("tool", text(r, n)));
            }
            m.push(Message::new("user", text(r, 3)));
        }
        m.push(Message::new("assistant", answer));
    }
    m
}

fn compare(tok: &Tokenizer, f: &Format, cache: &PromptCache, req: &[Message], think: bool) -> bool {
    let Ok(want) = f.render_tokens(tok, req, true, think) else { return false };
    let got = f.render_tokens_cached(tok, req, true, think, Some(cache)).unwrap();
    assert_eq!(want, got, "{}: cached render differs for {req:?}", f.name());
    true
}

fn exactness(tok: &Tokenizer, f: &Format, budget: u64, seed: u64) -> usize {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let cache = PromptCache::new(tok, budget);
    let mut checks = 0;
    for _ in 0..6 {
        let mut all = conversation(&mut r, f, 8);
        for end in 1..=all.len() {
            let mut req: Vec<Message> = all[..end].to_vec();
            if req.last().unwrap().role != "user" && f.name() != "chatml-qwen3" {
                continue;
            }
            if r.next(8) == 0 && req.len() > 2 {
                let i = r.next(req.len() - 1);
                let role = req[i].role.clone();
                req[i] = Message::new(role, text(&mut r, 5));
                all[i] = req[i].clone();
            }
            let think = r.next(2) == 0;
            checks += usize::from(compare(tok, f, &cache, &req, think));
            checks += usize::from(compare(tok, f, &cache, &req, !think));
        }
    }
    let st = cache.stats();
    assert!(budget < 100_000 || st.hits > 0, "{}: the cache is used", f.name());
    assert!(st.bytes <= budget, "{}: within the budget", f.name());
    checks
}

#[test]
fn cached_renders_are_exact() {
    let Some(tok) = common::qwen3_gguf() else { return common::skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let mut checks = 0;
    for mt in ["qwen3", "qwen2", "mistral", "gemma3", "phi4", "glm4", "deepseek", "deepseek_v2", "mamba"] {
        let f = ChatTemplate::for_model_type(mt).unwrap();
        checks += exactness(tok, &f, 1 << 20, 11);
        checks += exactness(tok, &f, 20_000, 12); // too small for most prompts: misses and evictions
    }
    let f = ChatTemplate::llama3("26 Jul 2024");
    checks += exactness(tok, &f, 1 << 20, 13);
    assert!(checks > 500, "{checks}");
}

#[test]
fn side_by_side_conversations_share_the_system_prompt() {
    let Some(tok) = common::qwen3_gguf() else { return common::skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let f = ChatTemplate::for_model_type("qwen3").unwrap();
    let mut r = Rng(5 | 1);
    let cache = PromptCache::new(tok, 1 << 22);
    let system = text(&mut r, 200);
    let mut convs = [vec![Message::new("system", system.clone())], vec![Message::new("system", system)]];
    for _ in 0..10 {
        for c in convs.iter_mut() {
            c.push(Message::new("user", text(&mut r, 20)));
            compare(tok, &f, &cache, c, false);
            c.push(Message::new("assistant", text(&mut r, 30)));
        }
    }
    let st = cache.stats();
    assert_eq!(st.hits, st.requests - 1, "every request but the first finds a prefix ({st:?})");
}

#[test]
fn a_cache_of_another_tokenizer_is_ignored() {
    let Some(tok) = common::qwen3_gguf() else { return common::skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let other = Tokenizer::from_json(r#"{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0]]}}"#, None).unwrap();
    let cache = PromptCache::new(&other, 1 << 20);
    let f = ChatTemplate::for_model_type("qwen3").unwrap();
    let m = [Message::new("user", "hi")];
    assert_eq!(f.render_tokens_cached(tok, &m, true, true, Some(&cache)).unwrap(), f.render_tokens(tok, &m, true, true).unwrap());
    assert_eq!(cache.stats().requests, 0);
}
