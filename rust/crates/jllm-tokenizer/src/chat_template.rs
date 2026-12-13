//! Port of `tokenizer/ChatTemplate.java`: the chat templates of the supported model families, each derived from the
//! Jinja `chat_template` in the model's tokenizer_config.json (minus tool calling) and checked against the official
//! Jinja render. They are hand-written, not interpreted (docs/30 §30.7.3).
//!
//! Get one with [`ChatTemplate::for_model_type`]; `enable_thinking` only matters to Qwen3 / Qwen3.5 / gpt-oss (when
//! false, an empty think block is pre-filled so the model answers directly).
//!
//! Control tokens come from the template; message content is encoded with special tokens disabled (plus the format's
//! [`Format::protected_tokens`]), so text like `<|im_end|>` inside a message cannot forge a turn boundary, while
//! non-special added tokens such as `<think>` are matched as the reference does. The rendered prompt already contains
//! the family's BOS token when its template has one (Llama 3, Mistral, Gemma, GLM-4, DeepSeek), so callers must not
//! prepend [`Tokenizer::bos_id`] again.
//!
//! Errors are `Error::InvalidArgument` with the Java messages (`invalid role: narrator`, ...).

use crate::prompt_cache::PromptCache;
use crate::tokenizer::{Tokenizer, IMAGE_MARK_TEXT};
use jllm_base::{Error, Result};

/// One chat message. A `null` Java content is the empty string here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Message {
        Message { role: role.into(), content: content.into() }
    }
}

/// The family of a template (the 20 formats of `ChatTemplate.java`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Llama3,
    Harmony,
    Llama4,
    Granite,
    Qwen3,
    Qwen35,
    Qwen3Vl,
    Qwen2,
    Deepseek,
    DeepseekV2,
    Mistral,
    Gemma,
    Gemma4,
    Phi3,
    Phi4,
    Phi4_14b,
    GlmEdge,
    Glm4,
    Smolvlm,
    Mamba,
}

/// A chat template bound to one model family.
#[derive(Clone, Debug)]
pub struct Format {
    kind: Kind,
    /// Llama 3.x `Today Date:` / gpt-oss `Current date:`: a fixed string, or `None` for the date of the render.
    date: Option<String>,
}

/// Namespace of the factory functions (`ChatTemplate` in Java).
pub struct ChatTemplate;

/// Python's `%b` in the C locale, for the Llama 3.x `Today Date:` line.
const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const QWEN3_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

/// The line the Qwen3.5 template puts into the system turn when thinking is on and no effort is given (xhigh).
const QWEN35_EFFORT: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

impl ChatTemplate {
    /// `forModelType(modelType)` without a tokenizer to disambiguate.
    pub fn for_model_type(model_type: &str) -> Result<Format> {
        Self::for_model_type_with(model_type, None)
    }

    /// `model_type` is the config.json `model_type`: qwen3, qwen2, llama, mistral, gemma2, gemma3(_text),
    /// gemma4(_text, _unified_text), phi3, glm (GLM-Edge), glm4, mamba. Also accepted: phi4, deepseek. `tok` is
    /// optional; it lets the factory tell apart families that share a model_type: Phi-3 (SentencePiece tokenizer,
    /// newline-delimited roles) vs Phi-4-mini (byte-level, no newlines), and DeepSeek-R1-Distill (a qwen2 or llama
    /// model whose vocabulary has `<｜User｜>`).
    pub fn for_model_type_with(model_type: &str, tok: Option<&Tokenizer>) -> Result<Format> {
        let t = model_type.to_lowercase().replace('-', "_");
        let deepseek_vocab = tok.is_some_and(|k| k.token_id("<｜User｜>") >= 0 && k.token_id("<｜Assistant｜>") >= 0);
        let f = |kind| Ok(Format { kind, date: None });
        match t.as_str() {
            "qwen3" | "qwen3_moe" | "qwen3_next" => f(Kind::Qwen3),
            // Qwen3.5 (GGUF qwen35): the 248k vocabulary and a template of its own
            "qwen3_5" => f(Kind::Qwen35),
            "qwen2" | "qwen2_5" | "qwen2_moe" => f(if deepseek_vocab { Kind::Deepseek } else { Kind::Qwen2 }),
            "smolvlm" | "idefics3" => f(Kind::Smolvlm),
            "qwen2vl" | "qwen2_vl" | "qwen2_5_vl" | "qwen25vl" => f(Kind::Qwen2),
            "qwen3vl" | "qwen3_vl" => f(Kind::Qwen3Vl),
            "llama" => {
                if deepseek_vocab {
                    return f(Kind::Deepseek);
                }
                if let Some(k) = tok {
                    if k.token_id("<end_of_utterance>") >= 0 && k.token_id("<fake_token_around_image>") >= 0 {
                        return f(Kind::Smolvlm); // SmolVLM / Idefics3: a Llama text model with its own turn format
                    }
                    if !k.is_byte_level() && k.token_id("<|start_header_id|>") < 0 {
                        return Err(Error::invalid(
                            "model_type llama with a SentencePiece tokenizer (Llama 2) has no chat template here; only Llama 3.x is supported",
                        ));
                    }
                }
                f(Kind::Llama3)
            }
            "deepseek_v2" => f(Kind::DeepseekV2),
            "deepseek" | "deepseek_r1" | "deepseek_v3" => f(Kind::Deepseek),
            "mistral" | "mixtral" => f(Kind::Mistral),
            "gemma" | "gemma2" | "gemma3" | "gemma3_text" => f(Kind::Gemma),
            "gemma4" | "gemma4_text" | "gemma4_unified" | "gemma4_unified_text" => f(Kind::Gemma4),
            // Phi-3.5-MoE uses the Phi-3 SentencePiece tokenizer and newline template
            "phi3" | "phimoe" => {
                if tok.is_some_and(|k| k.token_id("<|im_sep|>") >= 0) {
                    return f(Kind::Phi4_14b);
                }
                f(if tok.is_some_and(|k| k.is_byte_level()) { Kind::Phi4 } else { Kind::Phi3 })
            }
            "phi4" | "phi4_mini" => f(Kind::Phi4),
            "glm" => f(Kind::GlmEdge),
            "glm4" => f(Kind::Glm4),
            "mamba" | "mamba2" | "falcon_mamba" => f(Kind::Mamba),
            "gpt_oss" => f(Kind::Harmony),
            "llama4" | "llama4_text" => f(Kind::Llama4),
            "granitemoehybrid" | "granite" => f(Kind::Granite),
            _ => Err(Error::invalid(format!("no chat template for model_type \"{model_type}\""))),
        }
    }

    /// Llama 3.1/3.2 template with a fixed `Today Date:` string such as `"26 Jul 2024"` (the template's own fallback)
    /// instead of the date of the render; use it for reproducible prompts.
    pub fn llama3(date: &str) -> Format {
        Format { kind: Kind::Llama3, date: Some(date.to_string()) }
    }

    /// gpt-oss's harmony format with a fixed `Current date:` such as `"2025-08-05"` instead of the date of the render;
    /// use it for reproducible prompts.
    pub fn harmony(date: &str) -> Format {
        Format { kind: Kind::Harmony, date: Some(date.to_string()) }
    }

    /// Today as Python's `strftime("%d %b %Y")` in the C locale (the local date, like `LocalDate.now()`).
    pub fn today() -> String {
        use chrono::Datelike;
        let d = chrono::Local::now().date_naive();
        format_date(d.year(), d.month(), d.day())
    }
}

/// `String.format("%02d %s %d", day, MONTHS[month - 1], year)`.
pub fn format_date(year: i32, month: u32, day: u32) -> String {
    format!("{:02} {} {}", day, MONTHS[month as usize - 1], year)
}

/// Where a template writes: control strings (may contain special tokens) and untrusted text.
#[derive(Default)]
pub struct Out {
    texts: Vec<String>,
    control: Vec<bool>,
}

impl Out {
    fn ctl(&mut self, s: impl Into<String>) {
        self.texts.push(s.into());
        self.control.push(true);
    }

    fn txt(&mut self, s: &str) {
        // a picture in the message (U+FFFC) is a control piece of its own, so the content around it stays text
        let mut s = s;
        while let Some(i) = s.find(IMAGE_MARK_TEXT) {
            if i > 0 {
                self.texts.push(s[..i].to_string());
                self.control.push(false);
            }
            self.texts.push(IMAGE_MARK_TEXT.to_string());
            self.control.push(true);
            s = &s[i + IMAGE_MARK_TEXT.len()..];
        }
        if !s.is_empty() || self.texts.is_empty() || self.texts.last().map(String::as_str) != Some(IMAGE_MARK_TEXT) {
            self.texts.push(s.to_string());
            self.control.push(false);
        }
    }

    /// The pieces: text and whether it is a control string.
    pub fn pieces(&self) -> (&[String], &[bool]) {
        (&self.texts, &self.control)
    }
}

impl Format {
    /// Short family name, e.g. `chatml-qwen3`, `llama3`, `gemma`.
    pub fn name(&self) -> &'static str {
        match self.kind {
            Kind::Llama3 => "llama3",
            Kind::Harmony => "harmony",
            Kind::Llama4 => "llama4",
            Kind::Granite => "granite",
            Kind::Qwen3 => "chatml-qwen3",
            Kind::Qwen35 => "chatml-qwen35",
            Kind::Qwen3Vl => "chatml-qwen3vl",
            Kind::Qwen2 => "chatml-qwen2",
            Kind::Deepseek => "deepseek-r1",
            Kind::DeepseekV2 => "deepseek-v2",
            Kind::Mistral => "mistral",
            Kind::Gemma => "gemma",
            Kind::Gemma4 => "gemma4",
            Kind::Phi3 => "phi3",
            Kind::Phi4 => "phi4",
            Kind::Phi4_14b => "phi4-chatml",
            Kind::GlmEdge => "glm-edge",
            Kind::Glm4 => "glm4",
            Kind::Smolvlm => "smolvlm",
            Kind::Mamba => "plain",
        }
    }

    /// Added tokens the format uses as control markers although the tokenizer does not flag them `special` (DeepSeek's
    /// `<｜User｜>` / `<｜Assistant｜>`); message content never produces them. Special tokens are always protected.
    pub fn protected_tokens(&self) -> &'static [&'static str] {
        match self.kind {
            Kind::Deepseek => &["<｜User｜>", "<｜Assistant｜>"],
            _ => &[],
        }
    }

    fn stop_tokens(&self) -> &'static [&'static str] {
        match self.kind {
            Kind::Llama3 => &["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"],
            Kind::Harmony => &["<|return|>", "<|call|>", "<|endoftext|>"],
            Kind::Llama4 => &["<|eot|>", "<|end_of_text|>", "<|eom|>"],
            Kind::Granite => &["<|end_of_text|>"],
            Kind::Qwen3 | Kind::Qwen35 | Kind::Qwen3Vl | Kind::Qwen2 => &["<|im_end|>", "<|endoftext|>"],
            Kind::Deepseek => &["<｜end▁of▁sentence｜>"],
            Kind::DeepseekV2 => &["<｜end▁of▁sentence｜>"],
            Kind::Mistral => &["</s>"],
            Kind::Gemma => &["<end_of_turn>", "<eos>"],
            Kind::Gemma4 => &["<turn|>", "<eos>"],
            Kind::Phi3 => &["<|end|>", "<|endoftext|>", "<|assistant|>"],
            Kind::Phi4 => &["<|end|>", "<|endoftext|>"],
            Kind::Phi4_14b => &["<|im_end|>", "<|endoftext|>"],
            Kind::GlmEdge => &["<|endoftext|>", "<|user|>", "<|observation|>"],
            Kind::Glm4 => &["<|endoftext|>", "<|user|>", "<|observation|>"],
            Kind::Smolvlm => &["<end_of_utterance>"],
            Kind::Mamba => &["<|endoftext|>"],
        }
    }

    /// Ids of the tokens that end an assistant turn (end-of-turn and end-of-text), those the vocabulary has.
    pub fn stop_ids(&self, tok: &Tokenizer) -> Vec<i32> {
        let mut ids: Vec<i32> = Vec::new();
        for s in self.stop_tokens() {
            let id = tok.token_id(s);
            if id >= 0 && !ids.contains(&id) {
                ids.push(id);
            }
        }
        if ids.is_empty() && tok.eos_id() >= 0 {
            ids.push(tok.eos_id());
        }
        ids
    }

    /// The pieces of the prompt: control strings and message texts.
    pub fn pieces(&self, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> Result<Out> {
        let mut o = Out::default();
        self.script(messages, add_generation_prompt, enable_thinking, &mut o)?;
        Ok(o)
    }

    /// The prompt as text, exactly as the official Jinja template renders it.
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> Result<String> {
        Ok(self.pieces(messages, add_generation_prompt, enable_thinking)?.texts.concat())
    }

    /// The prompt as token ids (content tokenized with special tokens disabled).
    pub fn render_tokens(&self, tok: &Tokenizer, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> Result<Vec<i32>> {
        let o = self.pieces(messages, add_generation_prompt, enable_thinking)?;
        let protected: Vec<String> = self.protected_tokens().iter().map(|s| s.to_string()).collect();
        let mut enc = tok.new_sequence_protected(&protected);
        for (t, &c) in o.texts.iter().zip(&o.control) {
            if c {
                enc.special(t);
            } else {
                enc.text(t);
            }
        }
        Ok(enc.into_ids())
    }

    /// [`render_tokens`](Self::render_tokens) that reuses the ids of an earlier prompt this one extends; the ids are the
    /// same. `cache` may be `None`, and is ignored when it is for another tokenizer.
    pub fn render_tokens_cached(
        &self,
        tok: &Tokenizer,
        messages: &[Message],
        add_generation_prompt: bool,
        enable_thinking: bool,
        cache: Option<&PromptCache>,
    ) -> Result<Vec<i32>> {
        let Some(cache) = cache.filter(|c| std::ptr::eq(c.tokenizer(), tok)) else {
            return self.render_tokens(tok, messages, add_generation_prompt, enable_thinking);
        };
        let o = self.pieces(messages, add_generation_prompt, enable_thinking)?;
        let protected: Vec<String> = self.protected_tokens().iter().map(|s| s.to_string()).collect();
        Ok(cache.encode(self.name(), &o.texts, &o.control, &protected))
    }

    fn date(&self) -> String {
        self.date.clone().unwrap_or_else(|| match self.kind {
            Kind::Harmony => chrono::Local::now().date_naive().format("%Y-%m-%d").to_string(),
            _ => ChatTemplate::today(),
        })
    }

    fn script(&self, m: &[Message], gen_prompt: bool, think: bool, o: &mut Out) -> Result<()> {
        match self.kind {
            Kind::Llama3 => {
                o.ctl("<|begin_of_text|>");
                let mut first = 0;
                let mut system = String::new();
                if !m.is_empty() && m[0].role == "system" {
                    system = py_trim(&m[0].content).to_string();
                    first = 1;
                }
                o.ctl(format!(
                    "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: {}\n\n",
                    self.date()
                ));
                o.txt(&system);
                o.ctl("<|eot_id|>");
                for msg in &m[first..] {
                    let role = role(msg, &["system", "user", "assistant"])?;
                    o.ctl(format!("<|start_header_id|>{role}<|end_header_id|>\n\n"));
                    o.txt(py_trim(&msg.content));
                    o.ctl("<|eot_id|>");
                }
                if gen_prompt {
                    o.ctl("<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            }
            Kind::Harmony => {
                o.ctl(format!(
                    "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: {}\n\nReasoning: {}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>",
                    self.date(),
                    if think { "medium" } else { "low" }
                ));
                let mut first = 0;
                if !m.is_empty() && (m[0].role == "developer" || m[0].role == "system") {
                    let dev = &m[0].content;
                    first = 1;
                    if !dev.is_empty() {
                        o.ctl("<|start|>developer<|message|># Instructions\n\n");
                        o.txt(dev);
                        o.ctl("\n\n<|end|>");
                    }
                }
                for (i, msg) in m.iter().enumerate().skip(first) {
                    match msg.role.as_str() {
                        "assistant" => {
                            o.ctl("<|start|>assistant<|channel|>final<|message|>");
                            o.txt(&msg.content);
                            o.ctl(if i == m.len() - 1 && !gen_prompt { "<|return|>" } else { "<|end|>" });
                        }
                        "user" => {
                            o.ctl("<|start|>user<|message|>");
                            o.txt(&msg.content);
                            o.ctl("<|end|>");
                        }
                        "tool" => return Err(Error::invalid("tool messages are not supported by the gpt-oss chat format here")),
                        _ => {} // (like the template, any other role is skipped)
                    }
                }
                if gen_prompt {
                    o.ctl(if think { "<|start|>assistant" } else { "<|start|>assistant<|channel|>final<|message|>" });
                }
            }
            Kind::Llama4 => {
                o.ctl("<|begin_of_text|>");
                let mut first = 0;
                if !m.is_empty() && m[0].role == "system" {
                    let system = py_trim(&m[0].content);
                    first = 1;
                    if !system.is_empty() {
                        o.ctl("<|header_start|>system<|header_end|>\n\n");
                        o.txt(system);
                        o.ctl("<|eot|>");
                    }
                }
                for msg in &m[first..] {
                    if msg.role == "tool" || msg.role == "ipython" {
                        return Err(Error::invalid("tool messages are not supported by the Llama 4 chat format here"));
                    }
                    o.ctl(format!("<|header_start|>{}<|header_end|>\n\n", msg.role));
                    o.txt(&msg.content);
                    o.ctl("<|eot|>");
                }
                if gen_prompt {
                    o.ctl("<|header_start|>assistant<|header_end|>\n\n");
                }
            }
            Kind::Granite => {
                let mut first = 0;
                let mut system = "You are a helpful assistant. Please ensure responses are professional, accurate, and safe.";
                if !m.is_empty() && m[0].role == "system" {
                    first = 1;
                    if !m[0].content.is_empty() {
                        system = &m[0].content;
                    }
                }
                o.ctl("<|start_of_role|>system<|end_of_role|>");
                o.txt(system);
                o.ctl("<|end_of_text|>");
                o.txt("\n");
                for msg in &m[first..] {
                    if msg.role == "tool" {
                        return Err(Error::invalid("tool messages are not supported by the Granite chat format here"));
                    }
                    o.ctl(format!("<|start_of_role|>{}<|end_of_role|>", msg.role));
                    o.txt(&msg.content);
                    o.ctl("<|end_of_text|>");
                    o.txt("\n");
                }
                if gen_prompt {
                    o.ctl("<|start_of_role|>assistant<|end_of_role|>");
                }
            }
            Kind::Qwen3 => qwen3(m, gen_prompt, think, o)?,
            Kind::Qwen35 => qwen35(m, gen_prompt, think, o)?,
            Kind::Qwen3Vl => {
                for i in 0..m.len() {
                    let msg = &m[i];
                    let r = role(msg, &["system", "user", "assistant", "tool"])?;
                    if r == "tool" {
                        tool_response(m, i, o);
                        continue;
                    }
                    o.ctl(format!("<|im_start|>{r}\n"));
                    o.txt(&msg.content);
                    o.ctl("<|im_end|>\n");
                }
                if gen_prompt {
                    o.ctl("<|im_start|>assistant\n");
                }
            }
            Kind::Qwen2 => {
                if m.is_empty() || m[0].role != "system" {
                    o.ctl("<|im_start|>system\n");
                    o.txt("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.");
                    o.ctl("<|im_end|>\n");
                }
                for i in 0..m.len() {
                    let msg = &m[i];
                    let r = role(msg, &["system", "user", "assistant", "tool"])?;
                    if r == "tool" {
                        tool_response(m, i, o);
                        continue;
                    }
                    o.ctl(format!("<|im_start|>{r}\n"));
                    o.txt(&msg.content);
                    o.ctl("<|im_end|>\n");
                }
                if gen_prompt {
                    o.ctl("<|im_start|>assistant\n");
                }
            }
            Kind::Deepseek => {
                o.ctl("<｜begin▁of▁sentence｜>");
                let mut system = "";
                for msg in m {
                    if msg.role == "system" {
                        system = &msg.content; // the last system message wins
                    }
                }
                o.txt(system);
                for msg in m {
                    let r = role(msg, &["system", "user", "assistant"])?;
                    if r == "user" {
                        o.ctl("<｜User｜>");
                        o.txt(&msg.content);
                    } else if r == "assistant" {
                        let mut c = msg.content.as_str();
                        if let Some(end) = c.rfind("</think>") {
                            c = &c[end + "</think>".len()..];
                        }
                        o.ctl("<｜Assistant｜>");
                        o.txt(c);
                        o.ctl("<｜end▁of▁sentence｜>");
                    }
                }
                if gen_prompt {
                    o.ctl("<｜Assistant｜><think>\n");
                }
            }
            Kind::DeepseekV2 => {
                o.ctl("<｜begin▁of▁sentence｜>");
                for msg in m {
                    match role(msg, &["system", "user", "assistant"])? {
                        "system" => o.txt(&format!("{}\n\n", msg.content)),
                        "user" => o.txt(&format!("User: {}\n\n", msg.content)),
                        _ => {
                            o.txt(&format!("Assistant: {}", msg.content));
                            o.ctl("<｜end▁of▁sentence｜>");
                        }
                    }
                }
                if gen_prompt {
                    o.txt("Assistant:");
                }
            }
            Kind::Mistral => {
                let mut first = 0;
                let mut system: Option<&str> = None;
                if !m.is_empty() && m[0].role == "system" {
                    system = Some(&m[0].content);
                    first = 1;
                }
                for i in first..m.len() {
                    let r = m[i].role.as_str();
                    if r != "user" && r != "assistant" {
                        return Err(Error::invalid(
                            "Only user and assistant roles are supported, with the exception of an initial optional system message!",
                        ));
                    }
                    if (r == "user") != ((i - first) % 2 == 0) {
                        return Err(Error::invalid(
                            "After the optional system message, conversation roles must alternate user/assistant/user/assistant/...",
                        ));
                    }
                }
                o.ctl("<s>");
                for i in first..m.len() {
                    let r = role(&m[i], &["user", "assistant"])?;
                    if r == "user" {
                        o.ctl("[INST]");
                        let sys = match system {
                            Some(s) if i == m.len() - 1 => format!("{s}\n\n"),
                            _ => String::new(),
                        };
                        o.txt(&format!(" {sys}{}", m[i].content));
                        o.ctl("[/INST]");
                    } else {
                        o.txt(&format!(" {}", py_trim(&m[i].content)));
                        o.ctl("</s>");
                    }
                }
            }
            Kind::Gemma => {
                o.ctl("<bos>");
                let mut prefix = String::new();
                let mut first = 0;
                if !m.is_empty() && m[0].role == "system" {
                    prefix = format!("{}\n\n", m[0].content);
                    first = 1;
                }
                for i in first..m.len() {
                    let r = role(&m[i], &["system", "user", "assistant"])?;
                    if (r == "user") != ((i - first) % 2 == 0) {
                        return Err(Error::invalid("Conversation roles must alternate user/assistant/user/assistant/..."));
                    }
                    o.ctl(format!("<start_of_turn>{}\n", if r == "assistant" { "model" } else { r }));
                    o.txt(&format!("{}{}", if i == first { prefix.as_str() } else { "" }, py_trim(&m[i].content)));
                    o.ctl("<end_of_turn>\n");
                }
                if gen_prompt {
                    o.ctl("<start_of_turn>model\n");
                }
            }
            Kind::Gemma4 => {
                o.ctl("<bos>");
                let mut first = 0;
                if !m.is_empty() && m[0].role == "system" {
                    o.ctl("<|turn>system\n");
                    o.txt(py_trim(&m[0].content));
                    o.ctl("<turn|>\n");
                    first = 1;
                }
                for i in first..m.len() {
                    let r = role(&m[i], &["system", "user", "assistant"])?;
                    if (r == "user") != ((i - first) % 2 == 0) {
                        return Err(Error::invalid("Conversation roles must alternate user/assistant/user/assistant/..."));
                    }
                    o.ctl(format!("<|turn>{}\n", if r == "assistant" { "model" } else { r }));
                    o.txt(py_trim(&m[i].content));
                    o.ctl("<turn|>\n");
                }
                if gen_prompt {
                    o.ctl("<|turn>model\n<|channel>thought\n<channel|>");
                }
            }
            Kind::Phi3 => {
                for msg in m {
                    o.ctl(format!("<|{}|>\n", role(msg, &["system", "user", "assistant"])?));
                    o.txt(&msg.content);
                    o.ctl("<|end|>\n");
                }
                o.ctl(if gen_prompt { "<|assistant|>\n" } else { "<|endoftext|>" });
            }
            Kind::Phi4 => {
                for msg in m {
                    o.ctl(format!("<|{}|>", role(msg, &["system", "user", "assistant"])?));
                    o.txt(&msg.content);
                    o.ctl("<|end|>");
                }
                o.ctl(if gen_prompt { "<|assistant|>" } else { "<|endoftext|>" });
            }
            Kind::Phi4_14b => {
                for msg in m {
                    o.ctl(format!("<|im_start|>{}<|im_sep|>", role(msg, &["system", "user", "assistant"])?));
                    o.txt(&msg.content);
                    o.ctl("<|im_end|>");
                }
                if gen_prompt {
                    o.ctl("<|im_start|>assistant<|im_sep|>");
                }
            }
            Kind::GlmEdge => {
                for msg in m {
                    o.ctl(format!("<|{}|>\n", role(msg, &["system", "user", "assistant"])?));
                    o.txt(&msg.content);
                }
                if gen_prompt {
                    o.ctl("<|assistant|>\n");
                }
            }
            Kind::Glm4 => {
                o.ctl("[gMASK]<sop>");
                for msg in m {
                    if msg.role == "system" {
                        o.ctl("<|system|>\n");
                        o.txt(&msg.content);
                    }
                }
                for msg in m {
                    let r = role(msg, &["system", "user", "assistant", "observation"])?;
                    if r != "system" {
                        o.ctl(format!("<|{r}|>\n"));
                        o.txt(&msg.content);
                    }
                }
                if gen_prompt {
                    o.ctl("<|assistant|>");
                }
            }
            Kind::Smolvlm => {
                o.ctl("<|im_start|>");
                for msg in m {
                    match role(msg, &["system", "user", "assistant"])? {
                        "system" => {
                            o.txt(&msg.content);
                            o.ctl("\n\n");
                        }
                        "user" => {
                            o.ctl("User: ");
                            o.txt(&msg.content);
                            o.ctl("<end_of_utterance>\n");
                        }
                        _ => {
                            o.ctl("Assistant: ");
                            o.txt(&msg.content);
                            o.ctl("<end_of_utterance>\n");
                        }
                    }
                }
                if gen_prompt {
                    o.ctl("Assistant:");
                }
            }
            Kind::Mamba => {
                for (i, msg) in m.iter().enumerate() {
                    if i > 0 {
                        o.txt("\n");
                    }
                    o.txt(&msg.content);
                }
            }
        }
        Ok(())
    }
}

/// Qwen3 ChatML with thinking. Assistant turns before the last user query drop their reasoning; those after it (a
/// conversation that ends with the assistant) keep it as `<think>...</think>` the way the official template re-renders
/// them (`last_query_index`). Tool results become `<tool_response>` blocks in a user turn.
fn qwen3(m: &[Message], gen_prompt: bool, think: bool, o: &mut Out) -> Result<()> {
    for msg in m {
        if !QWEN3_ROLES.contains(&msg.role.as_str()) {
            return Err(Error::invalid(format!("invalid role: {}", msg.role)));
        }
    }
    // the last user message that is not a tool response is the last query
    let mut last_query: isize = m.len() as isize - 1;
    for i in (0..m.len()).rev() {
        let c = &m[i].content;
        if m[i].role == "user" && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>")) {
            last_query = i as isize;
            break;
        }
    }
    for i in 0..m.len() {
        let msg = &m[i];
        let r = msg.role.as_str();
        let last = i == m.len() - 1;
        if r == "assistant" {
            let (reasoning, content) = split_think(&msg.content);
            o.ctl("<|im_start|>assistant\n");
            if i as isize > last_query && (last || !reasoning.is_empty()) {
                o.ctl("<think>\n");
                o.txt(strip_nl(&reasoning));
                o.ctl("\n</think>\n\n");
            }
            o.txt(&content);
            o.ctl("<|im_end|>\n");
        } else if r == "tool" {
            tool_response(m, i, o);
        } else {
            o.ctl(format!("<|im_start|>{r}\n"));
            o.txt(&msg.content);
            o.ctl("<|im_end|>\n");
        }
    }
    if gen_prompt {
        o.ctl("<|im_start|>assistant\n");
        if !think {
            o.ctl("<think>\n\n</think>\n\n");
        }
    }
    Ok(())
}

/// `content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')` and what follows the last `</think>`.
fn split_think(content: &str) -> (String, String) {
    match content.find("</think>") {
        Some(end) => {
            let before = rstrip_nl(&content[..end]);
            let reasoning = match before.rfind("<think>") {
                Some(open) => lstrip_nl(&before[open + "<think>".len()..]),
                None => lstrip_nl(before),
            };
            let after = lstrip_nl(&content[content.rfind("</think>").unwrap() + "</think>".len()..]);
            (reasoning.to_string(), after.to_string())
        }
        None => (String::new(), content.to_string()),
    }
}

/// Qwen3.5 ChatML (the `chat_template` of the GGUF files, without vision and tool calls): leading `system` /
/// `developer` messages are merged (trimmed, joined by a newline) into one system turn, which starts with the
/// reasoning-effort line while thinking is on; every message's content is trimmed; every assistant turn carries its
/// `<think>` block (the template's `preserve_thinking` defaults to true; the reasoning is what precedes `</think>` in the
/// content, empty if none); the generation prompt opens the think block (`<think>\n`), or closes an empty one when
/// thinking is off. A system message after the first turn is an error.
fn qwen35(m: &[Message], gen_prompt: bool, think: bool, o: &mut Out) -> Result<()> {
    let mut num_sys = 0;
    let mut sys = String::new();
    for i in 0..m.len() {
        let r = m[i].role.as_str();
        if num_sys == i && (r == "system" || r == "developer") {
            let c = py_trim(&m[i].content);
            if !c.is_empty() {
                if !sys.is_empty() {
                    sys.push('\n');
                }
                sys.push_str(c);
            }
            num_sys += 1;
        }
    }
    if !sys.is_empty() || think {
        o.ctl("<|im_start|>system\n");
        if think {
            o.ctl(format!("{QWEN35_EFFORT}{}", if sys.is_empty() { "" } else { "\n\n" }));
        }
        o.txt(&sys);
        o.ctl("<|im_end|>\n");
    }
    for i in num_sys..m.len() {
        let msg = &m[i];
        let r = msg.role.as_str();
        if r == "system" || r == "developer" {
            return Err(Error::invalid("System message must be at the beginning."));
        }
        if r == "assistant" {
            let (reasoning, content) = split_think(&msg.content);
            o.ctl("<|im_start|>assistant\n<think>\n");
            o.txt(py_trim(&reasoning));
            o.ctl("\n</think>\n\n");
            o.txt(py_trim(&content));
            o.ctl("<|im_end|>\n");
        } else if r == "tool" {
            tool_response(m, i, o);
        } else if r == "user" {
            o.ctl("<|im_start|>user\n");
            o.txt(py_trim(&msg.content));
            o.ctl("<|im_end|>\n");
        } else {
            return Err(Error::invalid("Unexpected message role."));
        }
    }
    if gen_prompt {
        o.ctl(format!("<|im_start|>assistant\n{}", if think { "<think>\n" } else { "<think>\n\n</think>\n\n" }));
    }
    Ok(())
}

/// Qwen's tool results: consecutive tool messages share one user turn, each in a `<tool_response>` block.
fn tool_response(m: &[Message], i: usize, o: &mut Out) {
    if i == 0 || m[i - 1].role != "tool" {
        o.ctl("<|im_start|>user");
    }
    o.ctl("\n<tool_response>\n");
    o.txt(&m[i].content);
    o.ctl("\n</tool_response>");
    if i == m.len() - 1 || m[i + 1].role != "tool" {
        o.ctl("<|im_end|>\n");
    }
}

fn role<'a>(m: &'a Message, allowed: &[&str]) -> Result<&'a str> {
    if allowed.contains(&m.role.as_str()) {
        Ok(&m.role)
    } else {
        Err(Error::invalid(format!("invalid role: {}", m.role)))
    }
}

/// Python `str.lstrip('\n')`.
pub fn lstrip_nl(s: &str) -> &str {
    s.trim_start_matches('\n')
}

/// Python `str.rstrip('\n')`.
pub fn rstrip_nl(s: &str) -> &str {
    s.trim_end_matches('\n')
}

/// Python `str.strip('\n')`.
pub fn strip_nl(s: &str) -> &str {
    s.trim_matches('\n')
}

/// Jinja's `trim` filter, i.e. Python `str.strip()`.
pub fn py_trim(s: &str) -> &str {
    s.trim_matches(is_py_whitespace)
}

/// Python's `str.isspace` set as the Java code spells it: `\t..\r`, `U+001C..U+0020`, U+0085 and the `Zs`/`Zl`/`Zp`
/// characters (`Character.isSpaceChar`).
fn is_py_whitespace(c: char) -> bool {
    let u = c as u32;
    if u <= 0x20 {
        return (9..=13).contains(&u) || (0x1C..=0x20).contains(&u);
    }
    u == 0x85
        || matches!(u, 0xA0 | 0x1680 | 0x2028 | 0x2029 | 0x202F | 0x205F | 0x3000)
        || (0x2000..=0x200A).contains(&u)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs(v: &[(&str, &str)]) -> Vec<Message> {
        v.iter().map(|(r, c)| Message::new(*r, *c)).collect()
    }

    #[test]
    fn py_trim_matches_python_strip() {
        assert_eq!(py_trim("\u{a0} x\u{2003}\n\u{85}\u{1c}"), "x");
        assert_eq!(py_trim("\u{180e}x"), "\u{180e}x");
        assert_eq!(strip_nl("\n\nx\n y\n"), "x\n y");
    }

    #[test]
    fn date_format_is_python_b() {
        assert_eq!(format_date(2024, 7, 26), "26 Jul 2024");
        assert_eq!(format_date(2030, 1, 1), "01 Jan 2030");
        let today = ChatTemplate::today();
        let parts: Vec<&str> = today.split(' ').collect();
        assert_eq!(parts.len(), 3);
        assert!(MONTHS.contains(&parts[1]));
    }

    #[test]
    fn qwen3_thinking_disabled_prefills_an_empty_think_block() {
        let f = ChatTemplate::for_model_type("qwen3").unwrap();
        let r = f.render(&msgs(&[("system", "Be brief."), ("user", "Hi")]), true, false).unwrap();
        assert_eq!(
            r,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn factory_and_errors() {
        assert!(ChatTemplate::for_model_type("bert").unwrap_err().to_string().contains("no chat template"));
        let e = ChatTemplate::for_model_type("qwen3").unwrap().render(&msgs(&[("narrator", "x")]), true, true).unwrap_err();
        assert!(e.to_string().contains("invalid role"));
        assert_eq!(ChatTemplate::for_model_type("phi3").unwrap().name(), "phi3");
        assert_eq!(ChatTemplate::for_model_type("phimoe").unwrap().name(), "phi3");
        let sys_user = msgs(&[("system", "Be brief."), ("user", "Hi")]);
        assert_eq!(
            ChatTemplate::for_model_type("gemma2").unwrap().render(&sys_user, true, true).unwrap(),
            "<bos><start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(ChatTemplate::for_model_type("mamba").unwrap().render(&sys_user, true, true).unwrap(), "Be brief.\nHi");
        assert!(ChatTemplate::llama3("01 Jan 2030").render(&sys_user, true, true).unwrap().contains("Today Date: 01 Jan 2030\n\nBe brief."));
        // alternation like the Jinja templates
        for mt in ["mistral", "gemma3", "gemma2"] {
            let f = ChatTemplate::for_model_type(mt).unwrap();
            assert!(f.render(&msgs(&[("user", "a"), ("user", "b")]), true, true).unwrap_err().to_string().contains("alternate"));
            assert!(f.render(&msgs(&[("system", "s"), ("assistant", "a"), ("user", "b")]), true, true).is_err());
            assert!(!f.render(&msgs(&[("system", "s"), ("user", "a"), ("assistant", "b"), ("user", "c")]), true, true).unwrap().is_empty());
        }
        let e = ChatTemplate::for_model_type("mistral").unwrap().render(&msgs(&[("user", "a"), ("system", "late")]), true, true).unwrap_err();
        assert!(e.to_string().contains("Only user and assistant"));
    }
}
