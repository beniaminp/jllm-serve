//! Engine-level assertions of `EnginePipeTest` (pipelined greedy decoding gives the plain tokens, a follow-up request runs
//! on the cache the pipelined steps left), `PromptCacheTest` (the engine's `render_chat`), and the behaviours of `Engine.java`
//! that the other Java test programs rely on, against the deterministic mock model of `tests/mock`.
mod mock;
use jllm_engine::engine::cache_file;
use jllm_engine::engine::*;
use jllm_engine::sampling::{SamplingParams, TokenConstraint};
use jllm_model::backend::Backend;
use jllm_tokenizer::chat_template::{ChatTemplate, Message};
use jllm_tokenizer::{PromptCache, Tokenizer};
use mock::*;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn hash_model() -> Arc<MockModel> {
    Arc::new(MockModel::new(Mode::Hash))
}

fn prompt_of(n: usize, seed: i32) -> Vec<i32> {
    (0..n as i32).map(|i| 2 + (i * 7 + seed) % 26).collect()
}

fn generate_greedy(e: &Engine, prompt: &[i32], p: &SamplingParams) -> Completion {
    e.generate(prompt, p, &mut |_| Ok(()), NEVER).unwrap()
}

fn script_model(s: &str, start: usize) -> Arc<MockModel> {
    let m = MockModel::new(Mode::Script(byte_tokens(s).iter().map(|&t| t as u32).collect()));
    m.script_start.store(start, Ordering::SeqCst);
    Arc::new(m)
}

#[test]
fn greedy_matches_the_oracle_and_the_next_turn_reuses_the_prefix() {
    let m = hash_model();
    let e = engine(&m);
    let prompt = prompt_of(12, 0);
    let r = generate_greedy(&e, &prompt, &greedy(10));
    assert_eq!(r.tokens, greedy_oracle(&prompt, 10));
    assert_eq!(r.stats.prompt_tokens, 12);
    assert_eq!(r.stats.cached_tokens, 0);
    assert_eq!(r.finish_reason, FinishReason::Length);
    // the cache holds the prompt and every generated token that was fed (all but the last)
    assert_eq!(e.cached_length(), 12 + 9);
    let mut cached = prompt.clone();
    cached.extend(&r.tokens[..9]);
    assert_eq!(e.cached_tokens(), cached);
    // the next turn: the prompt plus 5 of the answer plus new text
    let mut p2 = prompt.clone();
    p2.extend(&r.tokens[..5]);
    p2.push(9);
    assert_eq!(e.cached_prefix(&p2), 17);
    m.clear_calls();
    let r2 = generate_greedy(&e, &p2, &greedy(6));
    assert_eq!(r2.stats.cached_tokens, 17);
    assert_eq!(r2.tokens, greedy_oracle(&p2, 6));
    let c = m.calls();
    assert_eq!(c[0], Call { kind: "forward", pos: 17, n: 1, wants_logits: true }, "only the last token is prefilled: {c:?}");
    // an identical prompt: the last token is always recomputed
    let r3 = generate_greedy(&e, &p2, &greedy(3));
    assert_eq!(r3.stats.cached_tokens, p2.len() - 1);
    // a different engine with no cache gives the same tokens (the reuse changes no arithmetic)
    assert_eq!(generate_greedy(&engine(&hash_model()), &p2, &greedy(6)).tokens, r2.tokens);
}

#[test]
fn prefill_runs_in_chunks_of_max_batch_and_only_the_last_wants_logits() {
    let m = hash_model();
    let e = engine(&m);
    let prompt = prompt_of(21, 3);
    generate_greedy(&e, &prompt, &greedy(1));
    let c = m.calls();
    assert_eq!(
        &c[..3],
        &[
            Call { kind: "forward", pos: 0, n: 8, wants_logits: false },
            Call { kind: "forward", pos: 8, n: 8, wants_logits: false },
            Call { kind: "forward", pos: 16, n: 5, wants_logits: true }
        ]
    );
}

#[test]
fn n_choices_prefill_once_and_use_seed_plus_i() {
    let m = hash_model();
    let e = engine(&m);
    let prompt = prompt_of(10, 1);
    let p = SamplingParams::new(0.8, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 7, 6, vec![]).unwrap();
    struct Rec(Vec<String>);
    impl ChoiceSink for Rec {
        fn start(&mut self, i: usize) -> io::Result<()> {
            self.0.push(format!("start{i}"));
            Ok(())
        }
        fn prefilled(&mut self, i: usize, lp: Option<&[Option<TokenLogprob>]>) -> io::Result<()> {
            assert!(lp.is_none());
            self.0.push(format!("prefilled{i}"));
            Ok(())
        }
        fn text(&mut self, _: usize, _: &str) -> io::Result<()> {
            Ok(())
        }
        fn done(&mut self, i: usize, _: &Completion) -> io::Result<()> {
            self.0.push(format!("done{i}"));
            Ok(())
        }
    }
    let mut rec = Rec(Vec::new());
    let rs = e.generate_choices(&prompt, &p, &Decoding::none(), 3, Some(&mut rec), NEVER).unwrap();
    assert_eq!(rec.0, ["start0", "prefilled0", "done0", "start1", "prefilled1", "done1", "start2", "prefilled2", "done2"]);
    for (i, r) in rs.iter().enumerate() {
        let single = generate_greedy(&engine(&hash_model()), &prompt, &p.with_seed(7 + i as i64));
        assert_eq!(r.tokens, single.tokens, "choice {i} samples with seed {}", 7 + i);
    }
    assert_eq!(rs[0].stats.cached_tokens, 0);
    assert_eq!(rs[1].stats.cached_tokens, prompt.len() - 1, "the prompt is prefilled once");
    assert_eq!(rs[2].stats.cached_tokens, prompt.len() - 1);
    // an unseeded request draws a fresh seed per choice: no panic, n results
    let un = SamplingParams { seed: -1, ..p.clone() };
    assert_eq!(e.generate_choices(&prompt, &un, &Decoding::none(), 2, None, NEVER).unwrap().len(), 2);
}

#[test]
fn stop_strings_across_partial_utf8() {
    // the model writes "ab日本語cd" one byte token at a time: 日 is three tokens
    let text = "ab日本語cd";
    let prompt = vec![2, 3];
    let run = |stop: &[&str], max: i32| {
        let m = script_model(text, prompt.len());
        let e = engine(&m);
        let p = SamplingParams { stop: stop.iter().map(|s| s.to_string()).collect(), max_tokens: max, ..greedy(max) };
        let pieces = Mutex::new(Vec::<String>::new());
        let r = e
            .generate(&prompt, &p, &mut |t| {
                pieces.lock().unwrap().push(t.to_string());
                Ok(())
            }, NEVER)
            .unwrap();
        let pieces = pieces.into_inner().unwrap();
        assert_eq!(pieces.concat(), r.text, "the sink gets exactly the text");
        assert!(max < 5 || pieces.iter().all(|p| !p.contains('\u{FFFD}')), "no piece splits a character: {pieces:?}");
        (r, pieces)
    };
    let (r, _) = run(&[], 13);
    assert_eq!((r.text.as_str(), r.finish_reason), ("ab日本語cd", FinishReason::Length));
    let (r, _) = run(&["本"], 40);
    assert_eq!((r.text.as_str(), r.finish_reason), ("ab日", FinishReason::Stop));
    // the worked example of docs 14.3: one unit held back, the pieces are exactly a, b, 日
    let (r, pieces) = run(&["本語"], 40);
    assert_eq!((r.text.as_str(), r.finish_reason), ("ab日", FinishReason::Stop));
    assert_eq!(pieces, ["a", "b", "日"]);
    // a stop string that straddles two characters, and one that is the first thing written
    let (r, _) = run(&["日本"], 40);
    assert_eq!((r.text.as_str(), r.finish_reason), ("ab", FinishReason::Stop));
    let (r, _) = run(&["a"], 40);
    assert_eq!((r.text.as_str(), r.finish_reason), ("", FinishReason::Stop));
    // two stops: the earliest in the text wins
    let (r, _) = run(&["語", "b日"], 40);
    assert_eq!(r.text, "a");
    // text held back for a stop string longer than what has come is flushed at the end
    let (r, pieces) = run(&["zzzzzz"], 5);
    assert_eq!((r.text.as_str(), r.finish_reason), ("ab日", FinishReason::Length));
    assert_eq!(pieces.concat(), "ab日");
    // ending inside a character releases what is there as the decoder's replacement character
    let (r, _) = run(&[], 4);
    assert_eq!(r.text.chars().next(), Some('a'));
    assert!(r.text.ends_with('\u{FFFD}'), "{:?}", r.text);
}

#[test]
fn logprobs_and_prompt_logprobs_are_the_models_own_distribution() {
    let m = hash_model();
    let e = engine(&m);
    let prompt = prompt_of(9, 4);
    let d = Decoding { logprobs: true, top_logprobs: 3, prompt_logprobs: true, ..Decoding::none() };
    let seen = Mutex::new(Vec::<i32>::new());
    struct S<'a>(&'a Mutex<Vec<i32>>);
    impl ChoiceSink for S<'_> {
        fn text(&mut self, _: usize, _: &str) -> io::Result<()> {
            Ok(())
        }
        fn token(&mut self, _: usize, lp: &TokenLogprob) -> io::Result<()> {
            self.0.lock().unwrap().push(lp.token);
            Ok(())
        }
    }
    let mut s = S(&seen);
    let rs = e.generate_choices(&prompt, &greedy(5), &d, 2, Some(&mut s), NEVER).unwrap();
    let r = &rs[0];
    // oracle logits along prompt + output
    let mut full = prompt.clone();
    full.extend(&r.tokens);
    let rows = rows_of(&full);
    let lg = |pos: usize| logits_from(&Mode::Hash, 0, rows[pos], pos);
    let lps = r.logprobs.as_ref().unwrap();
    assert_eq!(lps.len(), r.tokens.len());
    for (i, lp) in lps.iter().enumerate() {
        let want = TokenLogprob::of(&lg(prompt.len() - 1 + i), VOCAB, r.tokens[i], 3);
        assert_eq!(*lp, want);
        assert_eq!(lp.top_tokens[0], r.tokens[i], "greedy takes the most likely token");
        assert_eq!(lp.top_logprobs[0], lp.logprob);
        assert!(lp.top_logprobs.windows(2).all(|w| w[0] >= w[1]));
    }
    assert_eq!(seen.lock().unwrap().len(), 10, "both choices streamed their token logprobs");
    let pl = r.prompt_logprobs.as_ref().unwrap();
    assert_eq!(pl.len(), prompt.len());
    assert!(pl[0].is_none());
    for i in 1..prompt.len() {
        assert_eq!(pl[i].as_ref().unwrap(), &TokenLogprob::of(&lg(i - 1), VOCAB, prompt[i], 3));
    }
    assert_eq!(rs[1].prompt_logprobs, r.prompt_logprobs, "the prompt's logprobs are computed once");
    assert!((r.cumulative_logprob() - lps.iter().map(|l| f64::from(l.logprob)).sum::<f64>()).abs() < 1e-12);
    // the whole distribution sums to one
    let all = TokenLogprob::of(&lg(0), VOCAB, 0, VOCAB);
    let s: f64 = all.top_logprobs.iter().map(|&x| f64::from(x).exp()).sum();
    assert!((s - 1.0).abs() < 1e-4, "{s}");
    // prompt logprobs bypass the prefix cache
    let r3 = e.generate_choices(&prompt, &greedy(2), &d, 1, None, NEVER).unwrap();
    assert_eq!(r3[0].stats.cached_tokens, 0);
}

#[test]
fn cancellation() {
    let prompt = prompt_of(30, 2);
    // (a) while queued: nothing runs
    let m = hash_model();
    let e = engine(&m);
    let r = e.generate(&prompt, &greedy(5), &mut |_| Ok(()), &|| true).unwrap();
    assert_eq!((r.finish_reason, r.tokens.len(), r.stats.prompt_tokens), (FinishReason::Cancelled, 0, 30));
    assert!(m.calls().is_empty());
    // (b) during prefill: what is done stays cached, and a retry continues from there
    let m2 = m.clone();
    let r = e.generate(&prompt, &greedy(5), &mut |_| Ok(()), &|| !m2.calls().is_empty()).unwrap();
    assert_eq!(r.finish_reason, FinishReason::Cancelled);
    assert_eq!(e.cached_length(), 8, "one chunk of 8 is done");
    let retry = generate_greedy(&e, &prompt, &greedy(5));
    assert_eq!(retry.stats.cached_tokens, 8);
    assert_eq!(retry.tokens, greedy_oracle(&prompt, 5));
    // (c) during decoding: the tokens so far are kept
    let m3 = script_model("abcdefghij", 4);
    let e3 = engine(&m3);
    let n = AtomicUsize::new(0);
    let r = e3
        .generate(&[2, 3, 4, 5], &greedy(10), &mut |_| { n.fetch_add(1, Ordering::SeqCst); Ok(()) }, &|| n.load(Ordering::SeqCst) >= 3)
        .unwrap();
    assert_eq!((r.finish_reason, r.text.as_str()), (FinishReason::Cancelled, "abc"));
}

#[test]
fn a_failing_sink_leaves_the_cache_invalid_and_the_engine_usable() {
    let m = script_model("abcdefghij", 4);
    let e = engine(&m);
    let n = AtomicUsize::new(0);
    let err = e
        .generate(&[2, 3, 4, 5], &greedy(10), &mut |_| {
            if n.fetch_add(1, Ordering::SeqCst) == 2 { Err(io::Error::from(io::ErrorKind::BrokenPipe)) } else { Ok(()) }
        }, NEVER)
        .unwrap_err();
    assert!(matches!(err, EngineError::Io(_)), "{err}");
    assert_eq!(e.cached_length(), 0);
    let r = generate_greedy(&e, &[2, 3, 4, 5], &greedy(3));
    assert_eq!((r.stats.cached_tokens, r.text.as_str()), (0, "abc"));
}

#[test]
fn a_busy_engine_answers_overloaded_after_the_queue_timeout() {
    let m = hash_model();
    let e = Arc::new(engine_with(m.clone(), 100, None));
    m.hold.store(true, Ordering::SeqCst);
    let e2 = e.clone();
    let t = std::thread::spawn(move || generate_greedy(&e2, &prompt_of(5, 0), &greedy(2)));
    let t0 = std::time::Instant::now();
    while !e.busy() {
        assert!(t0.elapsed().as_secs() < 5);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let t1 = std::time::Instant::now();
    let err = e.generate(&prompt_of(5, 1), &greedy(2), &mut |_| Ok(()), NEVER).unwrap_err();
    let waited = t1.elapsed().as_millis();
    assert!(matches!(&err, EngineError::Overloaded(m) if m.contains("100 ms")), "{err}");
    assert!((90..2000).contains(&waited), "waited {waited} ms");
    m.hold.store(false, Ordering::SeqCst);
    assert_eq!(t.join().unwrap().tokens.len(), 2, "the running request is unaffected");
    assert!(!e.busy());
}

/// A constraint that wants exactly `want`, token by token, and says what is forced.
struct Want {
    want: Vec<i32>,
    i: usize,
}

impl TokenConstraint for Want {
    fn allows(&mut self, token: i32) -> bool {
        self.i < self.want.len() && self.want[self.i] == token
    }
    fn accept(&mut self, token: i32) -> jllm_base::Result<()> {
        assert!(self.allows(token));
        self.i += 1;
        Ok(())
    }
    fn can_end(&self) -> bool {
        self.i == self.want.len()
    }
    fn must_end(&self) -> bool {
        self.i == self.want.len()
    }
    fn jump(&self, _t: &Tokenizer, max: usize) -> Vec<i32> {
        self.want[self.i..].iter().take(max).copied().collect()
    }
}

#[test]
fn jump_forward_appends_forced_tokens_in_one_pass() {
    let want: Vec<i32> = (2..22).collect();
    let factory: ConstraintFactory = {
        let w = want.clone();
        Arc::new(move || Box::new(Want { want: w.clone(), i: 0 }))
    };
    let d = Decoding { constraint: Some(factory), ..Decoding::none() };
    let prompt = prompt_of(6, 0);
    let run = |jump: bool| {
        let m = hash_model();
        let e = engine(&m);
        e.set_jump_forward(jump);
        let r = e.generate_choices(&prompt, &greedy(40), &d, 1, None, NEVER).unwrap().remove(0);
        (r, m.calls())
    };
    let (with, calls_with) = run(true);
    let (without, calls_without) = run(false);
    assert_eq!(with.tokens, want, "the constraint decides the text");
    assert_eq!(without.tokens, want);
    assert_eq!(with.finish_reason, FinishReason::Stop);
    assert!(with.stats.forced_tokens > 0 && without.stats.forced_tokens == 0, "{:?}", with.stats);
    assert!(calls_with.len() < calls_without.len(), "{} passes with jump-forward, {} without", calls_with.len(), calls_without.len());
    assert!(calls_with.iter().any(|c| c.n == 8), "a forced run is fed like a prefill chunk: {calls_with:?}");
}

#[test]
fn rows_lost_at_a_checkpoint_are_computed_again() {
    let prompt = prompt_of(10, 5);
    let want = greedy_oracle(&prompt, 8);
    for lose in [5, 11, 14] {
        let m = hash_model();
        m.lose_after.store(lose, Ordering::SeqCst);
        let e = engine(&m);
        let r = generate_greedy(&e, &prompt, &greedy(8));
        assert_eq!(r.tokens, want, "rows lost after position {lose}");
        assert!(m.checkpoints.load(Ordering::SeqCst) > 0);
        assert_eq!(m.lose_after.load(Ordering::SeqCst), -1, "the loss happened");
    }
}

#[test]
fn pipelined_greedy_steps_give_the_plain_tokens_and_a_correct_cache() {
    // EnginePipeTest: the same tokens with and without the pipe, then a follow-up request on the cache it left behind
    let prompt = prompt_of(17, 2);
    let plain = {
        let m = hash_model();
        generate_greedy(&engine(&m), &prompt, &greedy(24))
    };
    let mut pm = MockModel::new(Mode::Hash);
    pm.pipe = true;
    let pm = Arc::new(pm);
    let e = engine(&pm);
    let r = generate_greedy(&e, &prompt, &greedy(24));
    assert!(pm.calls().iter().any(|c| c.kind == "pipe"), "the pipe was used");
    assert_eq!(r.tokens, plain.tokens);
    assert_eq!(r.tokens, greedy_oracle(&prompt, 24));
    assert!(e.cached_length() <= prompt.len() + r.tokens.len());
    let mut p2 = prompt.clone();
    p2.extend(&r.tokens[..2]);
    p2.push(5);
    let again = generate_greedy(&e, &p2, &greedy(10));
    assert_eq!(again.tokens, greedy_oracle(&p2, 10), "the follow-up request on the pipelined cache");
    assert_eq!(again.stats.cached_tokens, prompt.len() + 2);
    // penalties or logprobs switch the pipe off
    pm.clear_calls();
    let pen = SamplingParams { repetition_penalty: 1.2, ..greedy(5) };
    generate_greedy(&e, &p2, &pen);
    assert!(pm.calls().iter().all(|c| c.kind != "pipe"));
}

#[test]
fn a_recurrent_state_reuses_the_cache_only_for_an_exact_extension() {
    let mut m = MockModel::new(Mode::Hash);
    m.reuse = false;
    let m = Arc::new(m);
    let e = engine(&m);
    let prompt = prompt_of(12, 0);
    let r = generate_greedy(&e, &prompt, &greedy(6));
    let mut ext = prompt.clone();
    ext.extend(&r.tokens[..5]); // exactly what was fed
    ext.push(4);
    assert_eq!(generate_greedy(&e, &ext, &greedy(2)).stats.cached_tokens, 17, "an exact extension is reused");
    let mut div = ext.clone();
    div[14] = (div[14] % 26) + 2; // may or may not differ; force a difference
    div[14] = if div[14] == ext[14] { div[14] % 26 + 3 } else { div[14] };
    assert_ne!(div[14], ext[14]);
    assert_eq!(e.cached_prefix(&div), 0, "a prompt that diverges inside the cache restarts at 0");
    assert_eq!(generate_greedy(&e, &div, &greedy(2)).stats.cached_tokens, 0);
}

#[test]
fn paged_slots_adopt_blocks_another_slot_published() {
    let m = Arc::new(MockModel::paged(Mode::Hash, 64));
    let a = engine(&m);
    let b = engine(&m);
    let prompt = prompt_of(40, 1);
    let ra = generate_greedy(&a, &prompt, &greedy(5));
    assert_eq!(ra.tokens, greedy_oracle(&prompt, 5));
    assert!(b.cached_prefix(&prompt) >= 32, "the tree holds the first two blocks: {}", b.cached_prefix(&prompt));
    m.clear_calls();
    let rb = generate_greedy(&b, &prompt, &greedy(5));
    assert!(rb.stats.cached_tokens >= 32, "{:?}", rb.stats);
    assert_eq!(rb.tokens, ra.tokens, "adopted rows are the rows the other slot computed");
    let first = &m.calls()[0];
    assert!(first.pos >= 32, "prefill starts after the adopted prefix: {first:?}");
    // a request whose prompt shares only the first block
    let mut p3 = prompt[..20].to_vec();
    p3.extend(prompt_of(15, 9));
    let r3 = generate_greedy(&b, &p3, &greedy(4));
    assert_eq!(r3.tokens, greedy_oracle(&p3, 4));
    assert!(r3.stats.cached_tokens >= 16);
}

#[test]
fn an_idle_paged_slot_gives_its_blocks_back_and_the_conversation_stays_findable() {
    let clock = Arc::new(ManualClock::new(5_000_000_000));
    let m = Arc::new(MockModel::paged(Mode::Hash, 64));
    let e = engine_with(m.clone(), 0, Some(clock.clone()));
    let pool = e.kv_pool().unwrap().clone();
    let prompt = prompt_of(40, 6);
    generate_greedy(&e, &prompt, &greedy(5));
    assert!(pool.stats().used_blocks >= 3);
    assert_eq!(e.release_kv(1000), 0, "not idle long enough");
    clock.advance_ms(2000);
    let freed = e.release_kv(1000);
    assert!(freed >= 3, "{freed}");
    assert_eq!((pool.stats().used_blocks, e.cached_length()), (0, 0));
    assert!(pool.stats().cached_blocks >= 2, "the full blocks stay in the tree");
    assert_eq!(e.release_kv(0), 0, "nothing left to release");
    let r = generate_greedy(&e, &prompt, &greedy(5));
    assert!(r.stats.cached_tokens >= 32, "found again through the tree: {:?}", r.stats);
    // release_cache (a finished request in the mixed scheduler)
    e.release_cache();
    assert_eq!(pool.stats().used_blocks, 0);
    // never while a request runs
    m.hold.store(true, Ordering::SeqCst);
    let e = Arc::new(e);
    let e2 = e.clone();
    let t = std::thread::spawn(move || generate_greedy(&e2, &prompt_of(40, 7), &greedy(2)));
    while !e.busy() {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(e.release_kv(0), 0);
    m.hold.store(false, Ordering::SeqCst);
    t.join().unwrap();
}

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("jllm-engine-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn file_rows(path: &std::path::Path) -> (cache_file::Header, Vec<u64>) {
    let bytes = std::fs::read(path).unwrap();
    let h = cache_file::read_header(path).unwrap();
    let off = cache_file::header_bytes(&h).unwrap().len();
    (h, bytes[off..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect())
}

#[test]
fn a_saved_conversation_loads_into_another_engine_and_continues_bit_identically() {
    let m = hash_model();
    let e = engine(&m);
    let prompt = prompt_of(25, 3);
    let r = generate_greedy(&e, &prompt, &greedy(8));
    let f = tmp("roundtrip.kv");
    assert!(e.can_persist_cache());
    let n = e.save_cache(&f, "fp-1").unwrap();
    assert_eq!(n, 25 + 7);
    let (h, rows) = file_rows(&f);
    assert_eq!((h.fingerprint.as_str(), h.format.as_str(), h.tokens.len()), ("fp-1", "mock rows=u64", 32));
    assert_eq!(rows, rows_of(&h.tokens));
    assert_eq!(h.tokens, e.cached_tokens());
    // into a fresh engine, then a prompt that extends it
    let e2 = engine(&hash_model());
    assert_eq!(e2.load_cache(&f, "fp-1").unwrap(), 32);
    let mut p2 = prompt.clone();
    p2.extend(&r.tokens[..7]);
    p2.push(4);
    let r2 = generate_greedy(&e2, &p2, &greedy(6));
    assert_eq!(r2.stats.cached_tokens, 32);
    assert_eq!(r2.tokens, greedy_oracle(&p2, 6));
    // part of a file: the prefix a prompt shares
    let e3 = engine(&hash_model());
    assert_eq!(e3.load_cache_prefix(&f, "fp-1", 10).unwrap(), 10);
    assert_eq!(e3.cached_tokens(), prompt[..10].to_vec());
    let r3 = generate_greedy(&e3, &prompt, &greedy(4));
    assert_eq!((r3.stats.cached_tokens, r3.tokens), (10, greedy_oracle(&prompt, 4)));
    // a backend that cannot load part of a file loads all of it
    let mut mm = MockModel::new(Mode::Hash);
    mm.partial_load = false;
    let e4 = engine(&Arc::new(mm));
    assert_eq!(e4.load_cache_prefix(&f, "fp-1", 10).unwrap(), 32);
    // wrong model, wrong layout, longer than the context
    let err = e2.load_cache(&f, "fp-2").unwrap_err().to_string();
    assert!(err.contains("another model (fp-1)"), "{err}");
    let other = tmp("other.kv");
    cache_file::write(&other, &cache_file::Header { fingerprint: "fp-1".into(), format: "kv f16".into(), tokens: vec![1, 2] }, |_| Ok(())).unwrap();
    let err = e2.load_cache(&other, "fp-1").unwrap_err().to_string();
    assert!(err.contains("another layout (kv f16, this backend: mock rows=u64)"), "{err}");
    let big = tmp("big.kv");
    cache_file::write(&big, &cache_file::Header { fingerprint: "fp-1".into(), format: "mock rows=u64".into(), tokens: vec![3; CTX + 5] }, |_| Ok(())).unwrap();
    let err = e2.load_cache(&big, "fp-1").unwrap_err().to_string();
    assert!(err.contains("the context is 1024"), "{err}");
    assert_eq!(e2.cached_length(), 38, "a failure before the rows were read leaves the cache as it was");
}

#[test]
fn a_background_save_pins_only_what_it_still_has_to_write() {
    let m = hash_model();
    let e = Arc::new(engine(&m));
    let prompt = prompt_of(20, 8);
    let r = generate_greedy(&e, &prompt, &greedy(5));
    let f = tmp("pinned.kv");
    let before_tokens = e.cached_tokens();
    let ps = e.begin_save(&f, "fp").unwrap().expect("something is cached");
    assert_eq!(ps.tokens(), &before_tokens[..]);
    assert!(e.saving());
    // the next turn of the conversation only writes later positions: it runs without waiting for the write
    let mut next = prompt.clone();
    next.extend(&r.tokens[..4]);
    next.push(3);
    let r2 = generate_greedy(&e, &next, &greedy(3));
    assert_eq!(r2.tokens, greedy_oracle(&next, 3));
    // a request that diverges inside the pinned rows waits for the write
    let done = Arc::new(AtomicBool::new(false));
    let (e2, d2) = (e.clone(), done.clone());
    let div = prompt_of(20, 9);
    let t = std::thread::spawn(move || {
        let r = generate_greedy(&e2, &div, &greedy(2));
        d2.store(true, Ordering::SeqCst);
        r
    });
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(!done.load(Ordering::SeqCst), "it must wait while the rows are not written");
    assert_eq!(ps.write().unwrap(), before_tokens.len());
    let r3 = t.join().unwrap();
    assert_eq!(r3.tokens, greedy_oracle(&prompt_of(20, 9), 2));
    assert!(!e.saving());
    // the file holds the state of the moment the save began, whatever ran in between
    let (h, rows) = file_rows(&f);
    assert_eq!(h.tokens, before_tokens);
    assert_eq!(rows, rows_of(&before_tokens));
    // dropping a pending save without writing releases the pin and the gate
    generate_greedy(&e, &prompt, &greedy(2));
    let ps = e.begin_save(&f, "fp").unwrap().unwrap();
    drop(ps);
    assert!(!e.saving());
    generate_greedy(&e, &prompt_of(20, 10), &greedy(1)); // would deadlock if the pin were still set
}

#[test]
fn a_paged_save_takes_a_snapshot_and_pins_nothing() {
    let m = Arc::new(MockModel::paged(Mode::Hash, 64));
    let e = engine(&m);
    let prompt = prompt_of(40, 2);
    generate_greedy(&e, &prompt, &greedy(4));
    let before = e.cached_tokens();
    let f = tmp("paged.kv");
    let ps = e.begin_save(&f, "fp").unwrap().unwrap();
    // a request that overwrites rows of the saved conversation does not wait: blocks are copied before they are written
    let div = prompt_of(40, 5);
    assert_eq!(generate_greedy(&e, &div, &greedy(2)).tokens, greedy_oracle(&div, 2));
    ps.write().unwrap();
    let (h, rows) = file_rows(&f);
    assert_eq!(h.tokens, before);
    assert_eq!(rows, rows_of(&before));
    // and it loads back into a paged slot
    let e2 = engine(&m);
    assert_eq!(e2.load_cache(&f, "fp").unwrap(), before.len());
    assert_eq!(generate_greedy(&e2, &prompt, &greedy(2)).tokens, greedy_oracle(&prompt, 2));
}

#[test]
fn a_prefix_is_copied_between_slots_of_one_model() {
    let m = hash_model();
    let (a, b) = (engine(&m), engine(&m));
    let prompt = prompt_of(50, 4);
    generate_greedy(&a, &prompt, &greedy(3));
    let mut p2 = prompt.clone();
    p2.push(7);
    assert_eq!(b.adopt_prefix(&a, &p2).unwrap(), 50);
    assert_eq!(m.copies.load(Ordering::SeqCst), 1);
    assert_eq!(b.cached_length(), 50);
    let r = generate_greedy(&b, &p2, &greedy(4));
    assert_eq!(r.stats.cached_tokens, 50);
    assert_eq!(r.tokens, greedy_oracle(&p2, 4));
    assert_eq!(b.adopt_prefix(&b, &p2).unwrap(), 0, "itself");
    assert_eq!(b.adopt_prefix(&a, &p2).unwrap(), 0, "nothing longer to take");
    let other = engine(&hash_model());
    assert_eq!(other.adopt_prefix(&a, &p2).unwrap(), 0, "another model: no copy");
}

#[test]
fn pictures_are_fed_as_embeddings_and_two_pictures_are_two_prefixes() {
    let mut m = MockModel::new(Mode::Hash);
    m.embeds = true;
    let m = Arc::new(m);
    let e = engine(&m);
    let prompt = |hash: &str, v: f32| {
        let span = Span::new(2, 3, hash, vec![v, 0.0, v, 0.0, v, 0.0]);
        MediaPrompt::new(vec![2, 3, 5, 5, 5, 4, 6], vec![span], None, false).unwrap()
    };
    let (p1, p2) = (prompt("img-1", 1.0), prompt("img-2", 2.0));
    assert!(p1.identity()[2] >= 1 << 30 && p1.identity()[2] == p1.identity()[4] && p1.identity()[2] != p2.identity()[2]);
    assert_eq!(p1.tokens(), [2, 3, 5, 5, 5, 4, 6]);
    let d = Decoding::none();
    let r1 = e.generate_media(&p1, &greedy(4), &d, 1, None, NEVER).unwrap().remove(0);
    assert!(m.calls().iter().any(|c| c.kind == "embeds" && c.pos == 2 && c.n == 3), "{:?}", m.calls());
    let r1b = e.generate_media(&p1, &greedy(4), &d, 1, None, NEVER).unwrap().remove(0);
    assert_eq!(r1b.stats.cached_tokens, 6, "the same picture: everything but the last token");
    assert_eq!(r1b.tokens, r1.tokens);
    let r2 = e.generate_media(&p2, &greedy(4), &d, 1, None, NEVER).unwrap().remove(0);
    assert_eq!(r2.stats.cached_tokens, 2, "another picture shares only the text before it");
    let fresh = engine(&Arc::new({
        let mut f = MockModel::new(Mode::Hash);
        f.embeds = true;
        f
    }));
    assert_eq!(fresh.generate_media(&p2, &greedy(4), &d, 1, None, NEVER).unwrap()[0].tokens, r2.tokens);
    // errors
    let err = e.generate_media(&p1, &greedy(1), &Decoding { prompt_logprobs: true, ..d.clone() }, 1, None, NEVER).unwrap_err();
    assert!(err.to_string().contains("not available for a prompt with images"));
    let plain = engine(&hash_model());
    let err = plain.generate_media(&p1, &greedy(1), &d, 1, None, NEVER).unwrap_err();
    assert!(err.to_string().contains("cannot take image embeddings"), "{err}");
    assert!(MediaPrompt::new(vec![1, 2, 3], vec![Span::new(2, 3, "x", vec![0.0; 3])], None, false).is_err(), "a span that leaves the prompt");
    assert!(
        MediaPrompt::new(vec![1; 8], vec![Span::new(1, 3, "x", vec![0.0; 3]), Span::new(3, 2, "y", vec![0.0; 2])], None, false).is_err(),
        "overlapping spans"
    );
    assert_eq!(p1.span_at(3).map(|s| s.start), Some(2));
    assert!(p1.span_at(5).is_none() && p1.span_at(0).is_none());
    assert_eq!((p1.next_span_start(0), p1.next_span_start(2)), (2, 7));
}

#[test]
fn render_chat_through_the_prompt_cache_equals_a_full_render() {
    // the engine part of PromptCacheTest
    let m = hash_model();
    let e = engine(&m);
    let tok = e.tokenizer().clone();
    let cache = PromptCache::new(&tok, 1 << 20);
    let f = ChatTemplate::for_model_type("qwen3").unwrap();
    let mut conv = vec![Message::new("system", "be brief"), Message::new("user", "hello there")];
    for turn in 0..4 {
        let want = f.render_tokens(&tok, &conv, true, false).unwrap();
        assert_eq!(e.render_chat(&conv, false, Some(&cache)).unwrap(), want, "turn {turn}");
        assert_eq!(e.render_chat(&conv, false, None).unwrap(), want);
        conv.push(Message::new("assistant", format!("answer {turn} é日")));
        conv.push(Message::new("user", format!("question {turn}")));
    }
    assert!(cache.stats().requests >= 4);
}

#[test]
fn the_requests_priority_is_the_threads_priority_during_generation_only() {
    let m = hash_model();
    let e = engine(&m);
    assert_eq!(Priority::current(), Priority::Interactive);
    let d = Decoding::none().with_priority(Priority::Background);
    e.generate_choices(&prompt_of(12, 0), &greedy(3), &d, 1, None, NEVER).unwrap();
    let seen = m.priorities.lock().unwrap().clone();
    assert!(!seen.is_empty() && seen.iter().all(|&p| p == Priority::Background));
    assert_eq!(Priority::current(), Priority::Interactive);
    assert_eq!(Priority::parse(Some(" Background ")).unwrap(), Priority::Background);
    assert_eq!(Priority::parse(None).unwrap(), Priority::Interactive);
    assert_eq!(Priority::parse(Some("  ")).unwrap(), Priority::Interactive);
    assert_eq!(Priority::parse(Some("urgent")).unwrap_err().to_string(), "priority must be 'interactive' or 'background', got 'urgent'");
    let s = jllm_engine::engine::priority::enter(Priority::Background);
    assert_eq!(Priority::current(), Priority::Background);
    drop(s);
    assert_eq!(Priority::current(), Priority::Interactive);
}

#[test]
fn prompts_are_prepared_and_checked() {
    let m = hash_model();
    let e = engine(&m);
    assert_eq!(e.prepare_prompt(&[]).unwrap(), vec![EOS], "an empty prompt becomes one EOS");
    assert_eq!(e.prepare_prompt(&[4, 5]).unwrap(), vec![4, 5]);
    assert!(e.stop_token_ids().contains(&EOS));
    let long = vec![3; CTX];
    let err = e.generate(&long, &greedy(1), &mut |_| Ok(()), NEVER).unwrap_err();
    assert_eq!(err.to_string(), format!("prompt has {CTX} tokens, context is {CTX}"));
    // generation stops at the context
    let r = generate_greedy(&e, &vec![3; CTX - 2], &greedy(50));
    assert!(r.tokens.len() <= 2);
}

/// A speculator that drafts from the oracle continuation (corrupting every fourth draft) and verifies in one `forward_all`.
struct OracleSpec {
    oracle: Vec<i32>,
    emitted: usize,
    ready: Vec<i32>,
    new_pos: usize,
    drafted: u64,
    accepted: u64,
    steps: usize,
}

impl Speculation for OracleSpec {
    fn begin(&mut self, _prompt: &[i32]) {
        self.emitted = 0;
    }
    fn drafted(&self) -> u64 {
        self.drafted
    }
    fn accepted(&self) -> u64 {
        self.accepted
    }
    fn on_token(&mut self, _tok: i32) {
        self.emitted += 1;
    }
    fn plain_step(&mut self, _nanos: i64) {}
    fn step(&mut self, backend: &mut Backend, tok: i32, pos: usize, _ctx: usize, remaining: usize, _s: &mut jllm_engine::sampling::Sampler, _c: Option<&mut dyn TokenConstraint>) -> jllm_base::Result<bool> {
        let k = 3.min(remaining.saturating_sub(1));
        let mut d: Vec<i32> = self.oracle.iter().skip(self.emitted).take(k).copied().collect();
        if d.is_empty() {
            return Ok(false);
        }
        self.steps += 1;
        if self.steps.is_multiple_of(2) {
            *d.last_mut().unwrap() = 2 + (d[d.len() - 1] % 20);
        }
        let mut feed = vec![tok as u32];
        feed.extend(d.iter().map(|&t| t as u32));
        let mut rows = vec![0f32; feed.len() * VOCAB];
        backend.forward_all(&feed, pos, &mut rows, VOCAB)?;
        self.ready.clear();
        let mut acc = 0;
        for i in 0..feed.len() {
            let t = argmax(&rows[i * VOCAB..(i + 1) * VOCAB]);
            self.ready.push(t);
            if i < d.len() && t == d[i] {
                acc += 1;
            } else {
                break;
            }
        }
        self.new_pos = pos + 1 + acc;
        self.drafted += d.len() as u64;
        self.accepted += acc as u64;
        Ok(true)
    }
    fn ready(&self) -> &[i32] {
        &self.ready
    }
    fn pre_accepted(&self) -> usize {
        0
    }
    fn new_pos(&self) -> usize {
        self.new_pos
    }
}

#[test]
fn the_speculation_hook_gives_the_plain_tokens() {
    let prompt = prompt_of(14, 6);
    let want = greedy_oracle(&prompt, 30);
    let m = hash_model();
    let e = engine(&m);
    e.set_speculation(Some(Box::new(OracleSpec { oracle: want.clone(), emitted: 0, ready: vec![], new_pos: 0, drafted: 0, accepted: 0, steps: 0 }))).unwrap();
    let r = generate_greedy(&e, &prompt, &greedy(30));
    assert_eq!(r.tokens, want);
    assert!(r.stats.drafted_tokens > 0 && r.stats.accepted_tokens > 0 && r.stats.accepted_tokens < r.stats.drafted_tokens, "{:?}", r.stats);
    assert!(m.calls().iter().any(|c| c.kind == "forward_all"));
    // the cache the verification passes left is valid for the next request
    let mut p2 = prompt.clone();
    p2.extend(&r.tokens[..10]);
    p2.push(4);
    let o2 = greedy_oracle(&p2, 8);
    e.set_speculation(None).unwrap();
    let r2 = generate_greedy(&e, &p2, &greedy(8));
    assert_eq!(r2.stats.cached_tokens, prompt.len() + 10);
    assert_eq!(r2.tokens, o2);
}
