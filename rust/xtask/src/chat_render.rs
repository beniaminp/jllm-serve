//! Port of `ChatRender.java`: renders conversations with a built-in chat template and prints the prompts as a JSON array.
//!
//! `ChatRender model_type cases.json`, where the file is `[{"messages": [...], "think": true}]`.
#![forbid(unsafe_code)]

use jllm_base::json;
use jllm_base::Value;
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Message;

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.len() < 2 {
        return Err((1, "usage: ChatRender model_type cases.json".to_string()));
    }
    let f = ChatTemplate::for_model_type(&args[0]).map_err(|e| (1, e.to_string()))?;
    let text = std::fs::read_to_string(&args[1]).map_err(|e| (1, format!("{}: {e}", args[1])))?;
    let cases = json::parse(&text).map_err(|e| (1, e.to_string()))?;
    let cases = cases.as_array().ok_or_else(|| (1, "cases.json is not a JSON array".to_string()))?;
    let mut out = Vec::new();
    for o in cases {
        let mut msgs = Vec::new();
        if let Some(list) = o.list("messages") {
            for m in list {
                let mut content = m.str("content", "").to_string();
                if let Some(reasoning) = m.get("reasoning_content").and_then(Value::as_str) {
                    content = format!("<think>{reasoning}</think>{content}");
                }
                msgs.push(Message::new(m.str("role", ""), content));
            }
        }
        let think = o.bool("think", true);
        out.push(Value::Str(f.render(&msgs, true, think).map_err(|e| (1, e.to_string()))?));
    }
    println!("{}", json::write(&Value::Array(out)));
    Ok(())
}
