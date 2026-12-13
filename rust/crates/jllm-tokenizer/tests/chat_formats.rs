//! All 20 chat formats on 20 conversations (system, multi-turn, thinking, tool results, pictures, injected control
//! tokens, odd whitespace, invalid roles), with `gen` and `think` both on and off, against Java 21's `ChatTemplate`
//! (fixtures `chat_0.json`, `chat_1.json`): the rendered text or the error message, and, with the Qwen3 GGUF vocabulary,
//! the token ids of `renderTokens`.

mod common;

use jllm_tokenizer::chat_template::{ChatTemplate, Format, Message};
use jllm_tokenizer::Tokenizer;

fn format(key: &str, model_type: &str) -> Format {
    match model_type {
        "FIXED_LLAMA3" => ChatTemplate::llama3("26 Jul 2024"),
        "FIXED_HARMONY" => ChatTemplate::harmony("2025-08-05"),
        // a tokenizer with <|im_sep|> makes the phi3 model_type the 14B ChatML format
        "PHI4_14B" => {
            let t = Tokenizer::from_json(
                r#"{"model":{"type":"BPE","byte_fallback":true,"vocab":{"a":0},"merges":[]},
                    "added_tokens":[{"id":1,"content":"<|im_sep|>","special":true}]}"#,
                None,
            )
            .unwrap();
            ChatTemplate::for_model_type_with("phi3", Some(&t)).unwrap()
        }
        mt => ChatTemplate::for_model_type(mt).unwrap_or_else(|e| panic!("{key}: {e}")),
    }
}

#[test]
fn every_format_renders_like_java() {
    let tok = common::qwen3_gguf();
    if tok.is_none() {
        common::skip("Qwen3-0.6B-Q8_0.gguf not downloaded: only the rendered text is compared, not the ids");
    }
    let mut renders = 0;
    let mut errors = 0;
    let mut id_checks = 0;
    let mut formats_seen = 0;
    for part in 0..2 {
        let fx = common::tokenizer_fixture(&format!("chat_{part}.json"));
        let convs: Vec<Vec<Message>> = fx
            .list("convs")
            .unwrap()
            .iter()
            .map(|c| c.as_array().unwrap().iter().map(|m| Message::new(m.str("role", ""), m.str("content", ""))).collect())
            .collect();
        let jllm_base::Value::Object(formats) = fx.get("formats").unwrap() else { panic!() };
        for (key, f) in formats {
            let fmt = format(key, f.str("model_type", ""));
            assert_eq!(fmt.name(), f.str("name", ""), "{key}: name");
            let mut protected = fmt.protected_tokens().to_vec();
            protected.sort();
            assert_eq!(protected, common::strings(f.get("protected").unwrap()), "{key}: protected tokens");
            if let Some(tok) = tok {
                assert_eq!(fmt.stop_ids(tok), common::ints(f.get("stops").unwrap()), "{key}: stop ids");
            }
            formats_seen += 1;
            for r in f.list("results").unwrap() {
                let conv = &convs[r.num("conv", 0) as usize];
                let (add_gen, think) = (r.bool("gen", false), r.bool("think", false));
                let label = format!("{key} conv {} add_gen={add_gen} think={think}", r.num("conv", 0));
                let got = fmt.render(conv, add_gen, think);
                if let Some(Some(want_err)) = r.get("err").map(|e| e.as_str()) {
                    let e = got.expect_err(&label);
                    assert_eq!(e.to_string(), want_err, "{label}: error message");
                    errors += 1;
                    continue;
                }
                assert_eq!(got.expect(&label), r.str("render", ""), "{label}: text");
                renders += 1;
                if let (Some(tok), Some(ids)) = (tok, r.get("ids")) {
                    let got = fmt.render_tokens(tok, conv, add_gen, think).expect(&label);
                    assert_eq!(got, common::ints(ids), "{label}: ids");
                    id_checks += 1;
                }
            }
        }
    }
    assert_eq!(formats_seen, 20);
    assert_eq!(renders + errors, 20 * 20 * 4);
    assert!(errors > 100, "the error cases are part of the fixture ({errors})");
    if tok.is_some() {
        assert!(id_checks > 500, "{id_checks}");
    }
}

/// The Llama 3.x and gpt-oss formats written without a fixed date take the date of the render, like transformers'
/// `strftime_now`.
#[test]
fn dates_default_to_today() {
    let user = [Message::new("user", "hi")];
    let llama = ChatTemplate::for_model_type("llama").unwrap().render(&user, true, true).unwrap();
    assert!(llama.contains(&format!("Today Date: {}\n\n", ChatTemplate::today())));
    let oss = ChatTemplate::for_model_type("gpt_oss").unwrap().render(&user, true, true).unwrap();
    let date = chrono_today();
    assert!(oss.contains(&format!("Current date: {date}\n\n")), "{oss}");
}

fn chrono_today() -> String {
    // the same local date the template asks for, formatted yyyy-MM-dd without a second date library
    use std::process::Command;
    let out = Command::new("date").arg("+%Y-%m-%d").output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    out.unwrap_or_default()
}
