//! Port of `web/openai/OpenAiController.java`: the console's OpenAI-compatible endpoints over the loaded models
//! (`POST /v1/chat/completions`, `POST /v1/completions`; `GET /v1/models` and `/v1/models/{id}` are routed in
//! `routes.rs`). Supports streaming SSE, `n` / `best_of`, logprobs, `logit_bias`, `response_format`, `echo`, `suffix`,
//! tools (constrained through `ToolCallFormat` / `ToolCallConstraint`) and the console's `<think>` splitting into
//! `reasoning_content`.
#![forbid(unsafe_code)]

use super::chat_support as support;
use super::chat_support::{
    is_java_blank, jbool, jlist, jmap, jstr, opt_str, send_error, Deadline, Failure,
};
use super::loaded_model::LoadedModel;
use super::reasoning::{PartKind, ReasoningSplitter};
use super::tool_call_format::{self as tcf, Holdback};
use super::web_images as WebImages;
use super::ConsoleState;
use crate::handler::HandlerError;
use crate::openai;
use crate::request::{CancelFlag, Request};
use crate::response::Response;
use indexmap::IndexMap;
use jllm_base::{json, Value};
use jllm_engine::engine::{
    ChoiceSink, Completion, Decoding, Engine, EngineError, Lease as SlotLease, Stats, TokenLogprob,
};
use jllm_engine::sampling::SamplingParams;
use jllm_engine::settings::SettingsExt;
use jllm_media::vision::image_parts;
use jllm_media::vision::Rgb;
use jllm_tokenizer::Tokenizer;
use std::cell::RefCell;
use std::collections::HashSet;
use std::io;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// `POST /v1/chat/completions` (`chat = true`) or `POST /v1/completions`.
pub fn handle(state: &ConsoleState, req: &Request, res: &mut Response, chat: bool) -> Result<(), HandlerError> {
    if req.method != "POST" {
        send_error(res, 405, "use POST", "invalid_request_error", None)?;
        return Ok(());
    }
    if !support::is_json(req.header("content-type")) {
        send_error(res, 415, "Content-Type must be application/json", "invalid_request_error", None)?;
        return Ok(());
    }
    let text = req.body_text();
    let mut body = match json::parse_object(&text) {
        Ok(b) => b,
        Err(e) => {
            send_error(res, 400, &format!("invalid JSON: {e}"), "invalid_request_error", None)?;
            return Ok(());
        }
    };
    openai::header_priority(&mut body, req.header("x-jllm-priority"));
    let model = match state.models.resolve(opt_str(&body, "model")) {
        Ok(m) => m,
        Err(e) => {
            send_error(res, 404, e.message(), "invalid_request_error", Some("model_not_found"))?;
            return Ok(());
        }
    };
    let lease = match model.lease() {
        Ok(l) => l,
        Err(e) => {
            send_error(res, 503, e.message(), "server_error", Some("model_unavailable"))?;
            return Ok(());
        }
    };
    let gone_flag = req.cancel.clone();
    let result = completion(state, &body, &model, res, chat, &gone_flag);
    drop(lease);
    result
}

struct Prepared {
    prompt: Vec<i32>,
    _text_ids: Vec<i32>,
    media: Option<jllm_engine::engine::MediaPrompt>,
    params: SamplingParams,
    o: openai::Options,
    decoding: Decoding,
    echo_from: usize,
    echo_text: String,
    tool_names: HashSet<String>,
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

fn raw_text(body: &IndexMap<String, Value>) -> String {
    let mut p = body.get("prompt");
    if let Some(Value::Array(l)) = p {
        p = l.first();
    }
    match p {
        Some(Value::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

fn raw_prompt(tok: &Tokenizer, body: &IndexMap<String, Value>, max_prompt_bytes: i64) -> Result<Vec<i32>, support::RequestError> {
    let text = raw_text(body);
    support::check_prompt_bytes(support::utf8_length(&text), max_prompt_bytes)?;
    Ok(tok.encode(&text))
}

fn chat_prompt(
    state: &ConsoleState,
    engine: &Engine,
    body: &IndexMap<String, Value>,
    thinking_default: bool,
    json_out: bool,
    max_prompt_bytes: i64,
    tool_names: &mut HashSet<String>,
) -> Result<Vec<i32>, support::RequestError> {
    let msgs = support::messages(body, max_prompt_bytes)?;
    let mut block: Option<String> = None;
    let choice = body.get("tool_choice");
    let tools = jlist(body, "tools");
    if let Some(tools) = tools
        && !tools.is_empty()
        && !matches!(choice, Some(Value::Str(s)) if s == "none")
    {
        let mut specs: Vec<Value> = Vec::with_capacity(tools.len());
        for t in tools {
            let function = t
                .map("function")
                .map(|f| Value::Object(f.clone()))
                .unwrap_or(Value::Null);
            specs.push(Value::obj([
                ("type", Value::Str("function".into())),
                ("function", function),
            ]));
            tool_names.insert(t.map("function").map_or("", |f| jstr(f, "name", "")).to_string());
        }
        let instruction = match choice {
            Some(Value::Str(s)) if s == "required" => Some("You must call at least one of these functions.".to_string()),
            Some(Value::Object(_)) => {
                let name = choice
                    .and_then(|c| c.map("function"))
                    .map_or("", |f| jstr(f, "name", ""));
                Some(format!("You must call the function {name}."))
            }
            _ => None,
        };
        let block_text = tcf::tools_block(&specs, instruction.as_deref());
        support::check_prompt_bytes(support::utf8_length(&block_text), max_prompt_bytes)?;
        block = Some(block_text);
    }
    let given = body.contains_key("enable_thinking") || jmap(body, "chat_template_kwargs").is_some();
    let template = engine.template().name();
    if given
        && template != "chatml-qwen3"
        && !state.thinking_noted.swap(true, Ordering::AcqRel)
    {
        super::log_buffer::err(format!(
            "note: enable_thinking only applies to the Qwen3 chat template; this model uses \"{template}\", the field is ignored (reported once)"
        ));
    }
    let template_messages = tcf::to_template(&msgs, block.as_deref(), template);
    engine
        .render_chat(
            &template_messages,
            support::thinking(body, thinking_default) && !json_out,
            None,
        )
        .map_err(|e| support::RequestError::invalid(e.to_string()))
}

fn tool_calls(calls: &[tcf::Call], indexed: bool) -> Vec<Value> {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut call = IndexMap::new();
            call.insert("id".into(), Value::Str(c.id.clone()));
            call.insert("type".into(), Value::Str("function".into()));
            call.insert(
                "function".into(),
                Value::obj([
                    ("name", Value::Str(c.name.clone().unwrap_or_default())),
                    ("arguments", Value::Str(c.arguments_json())),
                ]),
            );
            if indexed {
                call.insert("index".into(), Value::Long(i as i64));
            }
            Value::Object(call)
        })
        .collect()
}

fn record_slot(model: &Arc<LoadedModel>, slot: &SlotLease, stats: &Stats) {
    model.record(stats);
    if let Some(store) = model.store() {
        store.after_request(model, slot.engine(), slot.index(), stats);
    }
}

#[allow(clippy::too_many_arguments)]
fn log(
    model: &str,
    slot_index: usize,
    chat: bool,
    messages: i32,
    tools: usize,
    choices: usize,
    st: &Stats,
    finish: &str,
) {
    super::log_buffer::err(format!(
        "{} {} [slot {}] {} msg{}{}{} | prompt {} tok ({} cached) {:.1} s | {} tok {:.1} tok/s | {}",
        if chat { "chat" } else { "completion" },
        model,
        slot_index,
        messages,
        if messages == 1 { "" } else { "s" },
        if tools > 0 { format!(", {tools} tools") } else { String::new() },
        if choices > 1 { format!(", {choices} choices") } else { String::new() },
        st.prompt_tokens,
        st.cached_tokens,
        st.prefill_ms / 1000.0,
        st.generated_tokens,
        st.tok_per_sec(),
        finish
    ));
}

fn completion(
    state: &ConsoleState,
    body: &IndexMap<String, Value>,
    model: &Arc<LoadedModel>,
    res: &mut Response,
    chat: bool,
    gone_flag: &CancelFlag,
) -> Result<(), HandlerError> {
    let gone = || gone_flag.is_set();
    let engine = model.engine();
    let tok = engine.tokenizer().clone();
    let s = state.settings.current();
    let model_id = model.id().to_string();
    let sampling_defaults = match s.sampling() {
        Ok(v) => v,
        Err(e) => {
            send_error(res, 400, &e.to_string(), "invalid_request_error", None)?;
            return Ok(());
        }
    };
    let allow_private = state.tools_config.general().fetch.allow_private_addresses;
    let prepared: Result<Prepared, support::RequestError> = (|| {
        support::check_unsupported(body, chat)?;
        let o = openai::parse(body, chat, tok.vocab_size() as i32)
            .map_err(|e| support::RequestError::invalid(e.to_string()))?;
        let ctx = engine.model().context_length();
        let configured_max = s.get_long("engine.max-prompt-bytes").unwrap_or(0);
        let max_prompt_bytes = if configured_max > 0 { configured_max } else { 16i64 * ctx as i64 };
        let ids: Vec<i32>;
        let mut images: Vec<Rgb> = Vec::new();
        let mut tool_names: HashSet<String> = HashSet::new();
        if chat {
            let raw = jlist(body, "messages").cloned();
            let ids_chat;
            if let Some(raw_msgs) = &raw
                && image_parts::has_images(raw_msgs)
            {
                let ex = WebImages::extract(raw_msgs, engine, &s, allow_private)?;
                let chat_body = WebImages::with_messages(body, ex.messages);
                images = ex.images;
                ids_chat = chat_prompt(
                    state,
                    engine,
                    &chat_body,
                    s.get_bool("chat.thinking").unwrap_or(false),
                    o.json(),
                    max_prompt_bytes,
                    &mut tool_names,
                )?;
            } else {
                ids_chat = chat_prompt(
                    state,
                    engine,
                    body,
                    s.get_bool("chat.thinking").unwrap_or(false),
                    o.json(),
                    max_prompt_bytes,
                    &mut tool_names,
                )?;
            }
            ids = ids_chat;
        } else if let Some(suffix) = &o.suffix {
            let text = raw_text(body);
            support::check_prompt_bytes(
                support::utf8_length(&text) + support::utf8_length(suffix),
                max_prompt_bytes,
            )?;
            ids = openai::fim_prompt(&tok, &text, suffix)
                .map_err(|e| support::RequestError::invalid(e.to_string()))?;
        } else {
            ids = raw_prompt(&tok, body, max_prompt_bytes)?;
        }
        let (prompt, text_ids, media, echo_from) = if !images.is_empty() {
            let mp = WebImages::prompt(engine, &ids, &images)?;
            let prompt = mp.identity().to_vec();
            let text_ids = mp.tokens().to_vec();
            (prompt, text_ids, Some(mp), 0usize)
        } else {
            let prompt = support::check_context(engine, &ids)?;
            let echo_from = prompt.len() - ids.len();
            (prompt.clone(), prompt, None, echo_from)
        };
        let echo_text = if o.echo { raw_text(body) } else { String::new() };
        let params = support::params_with(
            body,
            &sampling_defaults,
            ctx as i32 - prompt.len() as i32,
            o.echo,
        )?;
        let constrain_tools = chat && s.get_bool("engine.constrained-tools").unwrap_or(true);
        if chat && !constrain_tools {
            support::check_format_without_tool_constraint(body)?;
        }
        let decoding = if constrain_tools {
            let thinking = support::thinking(body, s.get_bool("chat.thinking").unwrap_or(false))
                && !o.json();
            tcf::decoding(
                o.decoding(&tok),
                body,
                engine,
                &text_ids,
                o.format.as_ref(),
                thinking,
            )
            .map_err(|e| support::RequestError::invalid(e.to_string()))?
        } else {
            o.decoding(&tok)
        };
        Ok(Prepared {
            prompt,
            _text_ids: text_ids,
            media,
            params,
            o,
            decoding,
            echo_from,
            echo_text,
            tool_names,
        })
    })();
    let Prepared {
        prompt,
        _text_ids,
        media,
        params,
        o,
        decoding,
        echo_from,
        echo_text,
        tool_names,
    } = match prepared {
        Ok(p) => p,
        Err(e) => {
            support::send_request_error(res, &e)?;
            return Ok(());
        }
    };
    let tools = !tool_names.is_empty();
    let stream = jbool(body, "stream", false);
    let stream_options = jmap(body, "stream_options");
    let separate_usage = stream_options.is_some();
    let include_usage = stream_options.is_none_or(|so| jbool(so, "include_usage", false));
    let id = format!(
        "{}{:x}-{}",
        if chat { "chatcmpl-" } else { "cmpl-" },
        now_ms(),
        state.openai_counter.fetch_add(1, Ordering::AcqRel) + 1
    );
    let created = now_ms() / 1000;
    let object = if chat {
        if stream { "chat.completion.chunk" } else { "chat.completion" }
    } else {
        "text_completion"
    };
    let deadline = Deadline::new(s.get_long("server.request-timeout-ms").unwrap_or(0));
    let reasoning_format = match body.get("reasoning_format") {
        Some(Value::Str(v)) => v.as_str(),
        _ => state.props.reasoning_format.as_str(),
    };
    let split_reasoning = chat && !reasoning_format.eq_ignore_ascii_case("none");
    let starts_in_think = split_reasoning && ReasoningSplitter::prompt_opens_think(engine, &_text_ids);
    let messages_count = if chat {
        jlist(body, "messages").map_or(1, |l| l.len() as i32)
    } else {
        1
    };
    let count = o.count();
    let user = opt_str(body, "user").map(str::to_string);
    let _prio = jllm_engine::engine::priority::enter(decoding.priority);
    let slot = match model.pick_with(&prompt, user.as_deref(), &gone) {
        Ok(s) => s,
        Err(EngineError::Abandoned) => {
            if model.closing() {
                send_error(
                    res,
                    503,
                    &format!("model {} is being unloaded", model.id()),
                    "server_error",
                    Some("model_unavailable"),
                )?;
                return Ok(());
            }
            return Err(HandlerError::Io(io::Error::other(
                "client disconnected while queued for a slot",
            )));
        }
        Err(EngineError::Overloaded(m)) => {
            send_error(res, 503, &m, "server_error", Some("overloaded"))?;
            return Ok(());
        }
        Err(e) => return Err(HandlerError::Failed(e.to_string())),
    };
    let e = slot.engine();

    if !stream {
        let cancel = || model.closing() || deadline.poll() || gone();
        let all = if let Some(mp) = &media {
            e.generate_media(mp, &params, &decoding, count, None, &cancel)
        } else {
            e.generate_choices(&prompt, &params, &decoding, count, None, &cancel)
        };
        let all = match all {
            Ok(a) => a,
            Err(EngineError::Overloaded(m)) => {
                send_error(res, 503, &m, "server_error", Some("overloaded"))?;
                return Ok(());
            }
            Err(EngineError::InvalidArgument(m)) => {
                send_error(res, 400, &m, "invalid_request_error", Some("context_length_exceeded"))?;
                return Ok(());
            }
            Err(EngineError::Abandoned) => {
                return Err(HandlerError::Io(io::Error::other("client disconnected")));
            }
            Err(other) => return Err(HandlerError::Failed(other.to_string())),
        };
        let total = openai::total(&all);
        record_slot(model, &slot, &total);
        if gone() {
            log(
                &model_id,
                slot.index(),
                chat,
                messages_count,
                tool_names.len(),
                count,
                &total,
                "cancelled: the client went away",
            );
            return Err(HandlerError::Io(io::Error::other("client disconnected")));
        }
        let chosen = openai::select(all, &o);
        let mut choices: Vec<Value> = Vec::with_capacity(chosen.len());
        let mut last_finish: Option<String> = None;
        for (i, r) in chosen.iter().enumerate() {
            let mut finish = deadline.finish_reason(r);
            let mut choice = IndexMap::new();
            choice.insert("index".into(), Value::Long(i as i64));
            if chat {
                let mut text = r.text.clone();
                let mut calls: Option<Vec<Value>> = None;
                if tools {
                    let parsed = tcf::parse(&text, &tool_names);
                    if !parsed.calls.is_empty() {
                        text = parsed.content;
                        calls = Some(tool_calls(&parsed.calls, false));
                        finish = "tool_calls".to_string();
                    }
                }
                let mut message = IndexMap::new();
                message.insert("role".into(), Value::Str("assistant".into()));
                if split_reasoning {
                    let (reasoning, answer) = ReasoningSplitter::split(&text, starts_in_think);
                    if !reasoning.is_empty() {
                        message.insert("reasoning_content".into(), Value::Str(reasoning));
                    }
                    text = answer;
                }
                let content = if calls.is_some() && is_java_blank(&text) {
                    Value::Null
                } else {
                    Value::Str(text)
                };
                message.insert("content".into(), content);
                if let Some(calls) = calls {
                    message.insert("tool_calls".into(), Value::Array(calls));
                }
                choice.insert("message".into(), Value::Object(message));
            } else {
                choice.insert(
                    "text".into(),
                    Value::Str(format!("{}{}", echo_text, r.text)),
                );
            }
            if o.logprobs {
                choice.insert(
                    "logprobs".into(),
                    openai::choice_logprobs(chat, r, &o, &prompt, echo_from, &tok),
                );
            }
            choice.insert("finish_reason".into(), Value::Str(finish.clone()));
            choices.push(Value::Object(choice));
            last_finish = Some(finish);
        }
        log(
            &model_id,
            slot.index(),
            chat,
            messages_count,
            tool_names.len(),
            count,
            &total,
            last_finish.as_deref().unwrap_or(""),
        );
        let response_body = Value::obj([
            ("id", Value::Str(id)),
            ("object", Value::Str(object.to_string())),
            ("created", Value::Long(created)),
            ("model", Value::Str(model_id)),
            ("choices", Value::Array(choices)),
            ("usage", support::usage(&total)),
        ]);
        support::send(res, 200, &json::write(&response_body))?;
        return Ok(());
    }

    // The headers go out now; a refusal after this point becomes an error event.
    let mut sse = support::Sse::new(res);
    let failure: Failure = Rc::new(RefCell::new(None));
    sse.start()?;
    let failed_flag = sse.failed_flag();
    let finished: Rc<RefCell<Vec<Completion>>> = Rc::new(RefCell::new(Vec::new()));
    let echoed = echo_text.clone();
    let last_finish: Rc<RefCell<Option<String>>> = Rc::new(RefCell::new(None));
    let keep = sse.keep_alive()?;
    let cancel = || {
        failure.borrow().is_some()
            || failed_flag.load(Ordering::Acquire)
            || model.closing()
            || deadline.poll()
            || gone()
    };
    let result;
    {
        let mut sink = StreamSink {
            sse: &mut sse,
            failure: failure.clone(),
            chat,
            o: &o,
            tool_names: &tool_names,
            tools,
            prompt: &prompt,
            echo_from,
            echoed: &echoed,
            tok: &tok,
            id: &id,
            object,
            created,
            model_id: &model_id,
            count,
            finished: finished.clone(),
            deadline: &deadline,
            split_reasoning,
            starts_in_think,
            include_usage,
            separate_usage,
            last_finish: last_finish.clone(),
            pending: Vec::new(),
            offset: 0,
            prompt_lps: None,
            splitter: None,
            holdback: None,
        };
        result = if let Some(mp) = &media {
            e.generate_media(mp, &params, &decoding, count, Some(&mut sink), &cancel)
        } else {
            e.generate_choices(&prompt, &params, &decoding, count, Some(&mut sink), &cancel)
        };
    }
    drop(keep);
    match result {
        Ok(_) => {}
        Err(EngineError::Overloaded(m)) => {
            sse.event(&Value::obj([(
                "error",
                Value::obj([
                    ("message", Value::Str(m)),
                    ("type", Value::Str("server_error".into())),
                    ("code", Value::Str("overloaded".into())),
                ]),
            )]))?;
            return Ok(());
        }
        Err(EngineError::InvalidArgument(m)) => {
            sse.event(&Value::obj([(
                "error",
                Value::obj([
                    ("message", Value::Str(m)),
                    ("type", Value::Str("invalid_request_error".into())),
                    ("code", Value::Str("context_length_exceeded".into())),
                ]),
            )]))?;
            return Ok(());
        }
        Err(other) => {
            let _ = sse.event(&Value::obj([(
                "error",
                Value::obj([
                    ("message", Value::Str("internal server error".into())),
                    ("type", Value::Str("server_error".into())),
                ]),
            )]));
            return Err(HandlerError::Failed(other.to_string()));
        }
    }
    let total = openai::total(&finished.borrow());
    record_slot(model, &slot, &total);
    let away = failure.borrow().is_some() || failed_flag.load(Ordering::Acquire) || gone();
    let logged_finish = if away {
        "cancelled: the client went away".to_string()
    } else {
        last_finish.borrow().clone().unwrap_or_default()
    };
    log(
        &model_id,
        slot.index(),
        chat,
        messages_count,
        tool_names.len(),
        count,
        &total,
        &logged_finish,
    );
    if away {
        return Err(HandlerError::Io(io::Error::other("client disconnected")));
    }
    if include_usage && separate_usage {
        let ev = Value::obj([
            ("id", Value::Str(id)),
            ("object", Value::Str(object.to_string())),
            ("created", Value::Long(created)),
            ("model", Value::Str(model_id)),
            ("choices", Value::Array(Vec::new())),
            ("usage", support::usage(&total)),
        ]);
        sse.event(&ev)?;
    }
    sse.raw("data: [DONE]\n\n")?;
    Ok(())
}

struct StreamSink<'a, 'r> {
    sse: &'a mut support::Sse<'r>,
    failure: Failure,
    chat: bool,
    o: &'a openai::Options,
    tool_names: &'a HashSet<String>,
    tools: bool,
    prompt: &'a [i32],
    echo_from: usize,
    echoed: &'a str,
    tok: &'a Tokenizer,
    id: &'a str,
    object: &'a str,
    created: i64,
    model_id: &'a str,
    count: usize,
    finished: Rc<RefCell<Vec<Completion>>>,
    deadline: &'a Deadline,
    split_reasoning: bool,
    starts_in_think: bool,
    include_usage: bool,
    separate_usage: bool,
    last_finish: Rc<RefCell<Option<String>>>,
    pending: Vec<TokenLogprob>,
    offset: i32,
    prompt_lps: Option<Vec<Option<TokenLogprob>>>,
    splitter: Option<ReasoningSplitter>,
    holdback: Option<Holdback>,
}

impl StreamSink<'_, '_> {
    fn event(&mut self, choice: Value, last: bool) {
        if self.failure.borrow().is_some() {
            return;
        }
        let mut ev = IndexMap::new();
        ev.insert("id".into(), Value::Str(self.id.to_string()));
        ev.insert("object".into(), Value::Str(self.object.to_string()));
        ev.insert("created".into(), Value::Long(self.created));
        ev.insert("model".into(), Value::Str(self.model_id.to_string()));
        ev.insert("choices".into(), Value::Array(vec![choice]));
        if last && self.include_usage && !self.separate_usage {
            let total = openai::total(&self.finished.borrow());
            ev.insert("usage".into(), support::usage(&total));
        }
        if let Err(e) = self.sse.event(&Value::Object(ev)) {
            *self.failure.borrow_mut() = Some(e);
        }
    }

    fn send(&mut self, i: usize, field: &str, piece: &str) {
        let mut choice = IndexMap::new();
        choice.insert("index".into(), Value::Long(i as i64));
        if self.chat {
            choice.insert(
                "delta".into(),
                Value::obj([(field, Value::Str(piece.to_string()))]),
            );
        } else {
            choice.insert("text".into(), Value::Str(piece.to_string()));
        }
        if self.o.logprobs {
            let lp = openai::drain_logprobs(self.chat, &mut self.pending, self.tok, &mut self.offset);
            choice.insert("logprobs".into(), lp.unwrap_or(Value::Null));
        }
        choice.insert("finish_reason".into(), Value::Null);
        self.event(Value::Object(choice), false);
    }

    fn feed_deltas(&mut self, i: usize, text: &str) {
        if self.split_reasoning {
            let parts = self
                .splitter
                .as_mut()
                .expect("splitter is created when reasoning splitting is on")
                .accept(text);
            for p in parts {
                match p.kind {
                    PartKind::Reasoning => self.send(i, "reasoning_content", &p.text),
                    PartKind::Content => self.send(i, "content", &p.text),
                }
            }
        } else {
            self.send(i, "content", text);
        }
    }

    fn feed_entry(&mut self, i: usize, text: &str) {
        if self.tools {
            let out = self
                .holdback
                .as_mut()
                .and_then(|h| h.accept(text));
            if let Some(s) = out {
                self.feed_deltas(i, &s);
            }
        } else {
            self.feed_deltas(i, text);
        }
    }

    fn finish_holdback(&mut self, i: usize) {
        let out = self.holdback.as_mut().and_then(|h| h.finish());
        if let Some(s) = out {
            self.feed_deltas(i, &s);
        }
    }

    fn finish_splitter(&mut self, i: usize) {
        let parts = self
            .splitter
            .as_mut()
            .map(|sp| sp.finish())
            .unwrap_or_default();
        for p in parts {
            match p.kind {
                PartKind::Reasoning => self.send(i, "reasoning_content", &p.text),
                PartKind::Content => self.send(i, "content", &p.text),
            }
        }
    }
}

impl ChoiceSink for StreamSink<'_, '_> {
    fn start(&mut self, i: usize) -> io::Result<()> {
        self.pending.clear();
        self.offset = 0;
        self.splitter = if self.split_reasoning {
            Some(ReasoningSplitter::new(self.starts_in_think))
        } else {
            None
        };
        self.holdback = if self.tools { Some(Holdback::new()) } else { None };
        if self.chat {
            let choice = Value::obj([
                ("index", Value::Long(i as i64)),
                (
                    "delta",
                    Value::obj([
                        ("role", Value::Str("assistant".into())),
                        ("content", Value::Str(String::new())),
                    ]),
                ),
                ("finish_reason", Value::Null),
            ]);
            self.event(choice, false);
        }
        Ok(())
    }

    fn prefilled(&mut self, i: usize, lps: Option<&[Option<TokenLogprob>]>) -> io::Result<()> {
        if i == 0 {
            self.prompt_lps = lps.map(|s| s.to_vec());
        }
        if self.o.echo {
            let mut choice = IndexMap::new();
            choice.insert("index".into(), Value::Long(i as i64));
            choice.insert("text".into(), Value::Str(self.echoed.to_string()));
            if self.o.logprobs {
                let lp = openai::echo_logprobs(
                    self.prompt,
                    self.echo_from,
                    self.prompt_lps.as_deref(),
                    self.tok,
                    &mut self.offset,
                );
                choice.insert("logprobs".into(), lp);
            }
            choice.insert("finish_reason".into(), Value::Null);
            self.event(Value::Object(choice), false);
        }
        Ok(())
    }

    fn text(&mut self, i: usize, text: &str) -> io::Result<()> {
        self.feed_entry(i, text);
        Ok(())
    }

    fn token(&mut self, _i: usize, lp: &TokenLogprob) -> io::Result<()> {
        self.pending.push(lp.clone());
        Ok(())
    }

    fn done(&mut self, i: usize, r: &Completion) -> io::Result<()> {
        self.finished.borrow_mut().push(r.clone());
        let mut finish = self.deadline.finish_reason(r);
        let mut calls: Option<Vec<Value>> = None;
        if self.tools {
            let parsed = tcf::parse(&r.text, self.tool_names);
            if !self.holdback.as_ref().is_some_and(|h| h.call_started()) {
                self.finish_holdback(i);
            }
            if !parsed.calls.is_empty() {
                calls = Some(tool_calls(&parsed.calls, true));
                finish = "tool_calls".to_string();
            }
        }
        if self.split_reasoning {
            self.finish_splitter(i);
        }
        *self.last_finish.borrow_mut() = Some(finish.clone());
        if let Some(calls) = calls {
            let choice = Value::obj([
                ("index", Value::Long(i as i64)),
                (
                    "delta",
                    Value::obj([("tool_calls", Value::Array(calls))]),
                ),
                ("finish_reason", Value::Null),
            ]);
            self.event(choice, false);
        }
        let mut last = IndexMap::new();
        last.insert("index".into(), Value::Long(i as i64));
        if self.chat {
            last.insert("delta".into(), Value::obj(std::iter::empty::<(String, Value)>()));
        } else {
            last.insert("text".into(), Value::Str(String::new()));
        }
        if self.o.logprobs {
            let lp = openai::drain_logprobs(self.chat, &mut self.pending, self.tok, &mut self.offset);
            last.insert("logprobs".into(), lp.unwrap_or(Value::Null));
        }
        last.insert("finish_reason".into(), Value::Str(finish));
        self.event(Value::Object(last), i == self.count - 1);
        Ok(())
    }
}

