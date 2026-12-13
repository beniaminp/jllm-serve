//! Port of `sampling/ToolCallConstraint.java`.
//!
//! Constrained tool calls in the Hermes / Qwen format: free text, and wherever the model opens a call with
//! `<tool_call>`, exactly
//!
//! ```text
//! <tool_call>
//! {"name": "NAME", "arguments": ARGS}
//! </tool_call>
//! ```
//!
//! where NAME is one of the offered functions and ARGS a JSON object matching that function's `parameters` schema
//! (compiled leniently: what the automaton cannot enforce is allowed), written with the canonical `json.dumps`
//! whitespace of the chat templates ([`JsonState`]). Text before, between and after calls is not constrained, nor
//! is a `<think>` block (a call written while thinking is not a call: `ToolCallFormat.parse` ignores it too).
//!
//! The envelope is fixed text, so after the opening tag the engine jump-forwards `\n{"name": "`, the rest of the
//! name once it is unambiguous, `", "arguments": `, and after the arguments `}\n</tool_call>`.
//!
//! Modes ([`Spec`]): with `tool_choice` "auto" the call is optional; "required" or a named function forces it: the
//! output must start with `<tool_call>` (after a thinking block when the model thinks), and may end only after a
//! call. With an answer schema (`response_format` next to `tools`) the output is either calls or a JSON answer
//! matching it.
//!
//! **Families.** The Java engine has one syntax, the Hermes one above: families whose own tool format differs
//! (Llama 3's bare JSON, Mistral's `[TOOL_CALLS]`) are served through the same Hermes prompt (docs/17 §17.7).
//! [`ToolCallSyntax::for_format`] is where a family-specific syntax would be chosen from the chat template's
//! family; today every family maps to [`ToolCallSyntax::Hermes`].

use super::byte_constraint::{ByteAutomaton, ByteConstraint, KeyBuilder, MaskCache, StateKey};
use super::json_constraint::JsonState;
use super::schema::{encode, Schema, K_OBJECT};
use super::table::TokenTable;
use super::trie::ByteFeed;
use jllm_base::{Error, Result, Value};
use jllm_tokenizer::chat_template::Format;
use std::sync::Arc;

const OPEN: &[u8] = b"<tool_call>";
const THINK: &[u8] = b"<think>";
const END_THINK: &[u8] = b"</think>";
/// The fixed parts of a call, around the name and the arguments.
const HEAD: &[u8] = b"\n{\"name\": \"";
const MID: &[u8] = b", \"arguments\": ";
const TAIL: &[u8] = b"}\n</tool_call>";
/// Whitespace allowed before a forced call or between calls in answer mode.
const MAX_WS: u32 = 8;

// phases
const FREE: u8 = 0;
const THINKING: u8 = 1;
const REQUIRE: u8 = 2;
const CALL: u8 = 3;
const ANSWER: u8 = 4;
const START: u8 = 5;
const AFTER: u8 = 6;
// call segments
const S_HEAD: u8 = 0;
const S_NAME: u8 = 1;
const S_MID: u8 = 2;
const S_ARGS: u8 = 3;
const S_TAIL: u8 = 4;

/// The tool-call syntax a family of chat templates is constrained to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolCallSyntax {
    /// `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`: Qwen's own, and the one the prompt asks of
    /// every other family.
    Hermes,
}

impl ToolCallSyntax {
    /// The syntax for the family of a chat template ([`Format::name`]: `chatml-qwen3`, `llama3`, `mistral`, ...).
    /// Every family is served through the Hermes prompt, as in Java.
    pub fn for_format(_format: &Format) -> ToolCallSyntax {
        ToolCallSyntax::Hermes
    }
}

struct SpecData {
    names: Vec<Vec<u8>>, // as written between the quotes (JSON-escaped UTF-8)
    args: Vec<Schema>,
    required: bool,
    thinking: bool,
    answer: Option<Schema>, // None = free text outside calls
    cache: MaskCache,
}

/// The compiled functions of a request: names and argument schemas, plus the mode. Immutable apart from its mask
/// cache; build it once per request (or keep it for a tool set that recurs) and create a constraint per sequence.
#[derive(Clone)]
pub struct Spec(Arc<SpecData>);

impl Spec {
    /// `tools`: OpenAI tool entries (`{"type": "function", "function": {"name", "parameters"}}`, or the function
    /// objects themselves). An error for a tool without a name or with a malformed schema.
    pub fn compile(tools: &[Value]) -> Result<Spec> {
        let mut names: Vec<Vec<u8>> = Vec::new();
        let mut args: Vec<Schema> = Vec::new();
        for t in tools {
            let f = match t.get("function") {
                Some(f @ Value::Object(_)) => Some(f),
                _ => matches!(t, Value::Object(_)).then_some(t),
            };
            let name = f.map_or("", |f| f.str("name", ""));
            if f.is_none_or(|f| !matches!(f.get("name"), Some(Value::Str(_)))) || name.is_empty() {
                return Err(Error::invalid("each tool needs a function name"));
            }
            names.push(encode(name).into_bytes());
            let params = f.and_then(|f| f.get("parameters")).filter(|p| matches!(p, Value::Object(m) if !m.is_empty()));
            let mut s = match params {
                None => Schema::any_object(),
                Some(p) => Schema::compile_with(p, true).map_err(|e| Error::invalid(format!("tool {name}: {e}")))?,
            };
            if s.kinds() & K_OBJECT == 0 {
                s = Schema::any_object(); // arguments are always an object
            }
            args.push(s);
        }
        if names.is_empty() {
            return Err(Error::invalid("no tools"));
        }
        Ok(Spec(Arc::new(SpecData { names, args, required: false, thinking: false, answer: None, cache: MaskCache::new() })))
    }

    fn with(&self, f: impl FnOnce(&SpecData) -> SpecData) -> Spec {
        Spec(Arc::new(f(&self.0)))
    }

    /// Only the function `name` may be called, and a call must be made (a named `tool_choice`).
    pub fn only(&self, name: &str) -> Result<Spec> {
        let n = encode(name).into_bytes();
        let d = &self.0;
        match d.names.iter().position(|x| *x == n) {
            Some(i) => Ok(Spec(Arc::new(SpecData {
                names: vec![n],
                args: vec![d.args[i].clone()],
                required: true,
                thinking: d.thinking,
                answer: d.answer.clone(),
                cache: MaskCache::new(),
            }))),
            None => Err(Error::invalid(format!("tool_choice names the function '{name}', which is not in 'tools'"))),
        }
    }

    fn copy_with(d: &SpecData, required: bool, thinking: bool) -> SpecData {
        SpecData {
            names: d.names.clone(),
            args: d.args.clone(),
            required,
            thinking,
            answer: d.answer.clone(),
            cache: d.cache.clone(),
        }
    }

    /// `required`: whether a call must be made (`tool_choice: "required"`).
    pub fn required(&self, required: bool) -> Spec {
        self.with(|d| Self::copy_with(d, required, d.thinking))
    }

    /// `thinking`: whether the model may open a `<think>` block before a forced call (Qwen3 with thinking on);
    /// otherwise a forced call starts the output and is jump-forwarded at once.
    pub fn thinking(&self, thinking: bool) -> Spec {
        self.with(|d| Self::copy_with(d, d.required, thinking))
    }

    /// `answer`: the schema a non-call answer must match (`response_format`), or `None` for free text.
    pub fn answer(&self, answer: Option<&Schema>) -> Spec {
        let d = &self.0;
        let same = match (answer, &d.answer) {
            (None, None) => true,
            (Some(a), Some(b)) => a.same(b),
            _ => false,
        };
        if same {
            return self.clone();
        }
        Spec(Arc::new(SpecData {
            names: d.names.clone(),
            args: d.args.clone(),
            required: d.required,
            thinking: d.thinking,
            answer: answer.cloned(),
            cache: MaskCache::new(),
        }))
    }

    /// Number of functions.
    pub fn size(&self) -> usize {
        self.0.names.len()
    }
}

/// The automaton of a tool-call constraint.
#[derive(Clone)]
pub struct ToolState {
    spec: Spec,
    phase: u8,
    open_m: usize,  // free text: bytes of <tool_call> matched at the end
    think_m: usize, // free text: bytes of <think> matched; thinking: bytes of </think>
    thought: bool,  // a thinking block was closed (or the prompt closed it)
    calls: u32,
    // REQUIRE / AFTER / START: a tag being written, and the whitespace before it
    tag_len: usize,
    tag_mask: u8, // 1: <tool_call> still possible, 2: <think> still possible
    ws: u32,
    // CALL
    seg: u8,
    off: usize,
    name: Vec<u8>,
    chosen: i32,
    args: Option<JsonState>,
    // ANSWER / START
    answer: Option<JsonState>,
}

impl ToolState {
    /// How many calls were completed so far.
    pub fn calls(&self) -> u32 {
        self.calls
    }

    fn new(spec: &Spec) -> ToolState {
        ToolState {
            spec: spec.clone(),
            phase: FREE,
            open_m: 0,
            think_m: 0,
            thought: false,
            calls: 0,
            tag_len: 0,
            tag_mask: 0,
            ws: 0,
            seg: 0,
            off: 0,
            name: Vec::new(),
            chosen: -1,
            args: None,
            answer: None,
        }
    }

    /// The phase after a thinking block, or at the start (when the prompt opened none).
    fn after_thinking(&mut self) {
        let d = &self.spec.0;
        if let Some(ans) = &d.answer {
            self.phase = if d.required { REQUIRE } else { START };
            if self.phase == START {
                self.answer = Some(JsonState::start(ans, false));
            }
        } else {
            self.phase = if d.required && self.calls == 0 { REQUIRE } else { FREE };
        }
        self.tag_len = 0;
        self.tag_mask = 0;
        self.ws = 0;
        self.open_m = 0;
        self.think_m = 0;
    }

    fn free(&mut self, b: u8) -> bool {
        self.open_m = if OPEN[self.open_m] == b { self.open_m + 1 } else if b == b'<' { 1 } else { 0 };
        self.think_m = if THINK[self.think_m] == b { self.think_m + 1 } else if b == b'<' { 1 } else { 0 };
        if self.open_m == OPEN.len() {
            self.start_call();
        } else if self.think_m == THINK.len() {
            self.phase = THINKING;
            self.think_m = 0;
            self.open_m = 0;
        }
        true
    }

    fn thinking(&mut self, b: u8) -> bool {
        self.think_m = if END_THINK[self.think_m] == b { self.think_m + 1 } else if b == b'<' { 1 } else { 0 };
        if self.think_m == END_THINK.len() {
            self.thought = true;
            self.after_thinking();
        }
        true
    }

    /// A tag must come (REQUIRE: a call, or a thinking block first; AFTER: another call; START: or the answer).
    fn tag(&mut self, b: u8) -> bool {
        if self.tag_len == 0 {
            let ws_ok = self.phase == AFTER || self.phase == START || self.thought;
            if ws_ok && matches!(b, b' ' | b'\n' | b'\t' | b'\r') {
                self.ws += 1;
                return self.ws <= MAX_WS;
            }
            if self.phase == START && b != b'<' {
                // the answer starts
                self.phase = ANSWER;
                return self.answer.as_mut().unwrap().feed(b);
            }
            self.tag_mask = 1 | if self.phase == REQUIRE && self.spec.0.thinking && !self.thought { 2 } else { 0 };
        }
        let mut m = 0u8;
        if self.tag_mask & 1 != 0 && self.tag_len < OPEN.len() && OPEN[self.tag_len] == b {
            m |= 1;
        }
        if self.tag_mask & 2 != 0 && self.tag_len < THINK.len() && THINK[self.tag_len] == b {
            m |= 2;
        }
        if m == 0 {
            return false;
        }
        self.tag_mask = m;
        self.tag_len += 1;
        if m & 1 != 0 && self.tag_len == OPEN.len() {
            self.start_call();
        } else if m & 2 != 0 && self.tag_len == THINK.len() {
            self.phase = THINKING;
            self.think_m = 0;
        }
        true
    }

    fn start_call(&mut self) {
        self.phase = CALL;
        self.seg = S_HEAD;
        self.off = 0;
        self.name.clear();
        self.chosen = -1;
        self.args = None;
        self.open_m = 0;
        self.think_m = 0;
        self.tag_len = 0;
        self.ws = 0;
    }

    fn call(&mut self, b: u8) -> bool {
        match self.seg {
            S_HEAD | S_MID | S_TAIL => {
                let lit = match self.seg {
                    S_HEAD => HEAD,
                    S_MID => MID,
                    _ => TAIL,
                };
                if lit[self.off] != b {
                    return false;
                }
                self.off += 1;
                if self.off == lit.len() {
                    self.off = 0;
                    match self.seg {
                        S_HEAD => self.seg = S_NAME,
                        S_MID => {
                            self.seg = S_ARGS;
                            let schema = &self.spec.0.args[self.chosen as usize];
                            self.args = Some(JsonState::start(schema, true));
                        }
                        _ => {
                            // the call is complete
                            self.calls += 1;
                            self.args = None;
                            self.phase = if self.spec.0.answer.is_some() { AFTER } else { FREE };
                            self.open_m = 0;
                            self.think_m = 0;
                        }
                    }
                }
                true
            }
            S_NAME => {
                let mut n = self.name.clone();
                n.push(b);
                let d = &self.spec.0;
                if d.names.iter().any(|c| c.len() >= n.len() && c[..n.len()] == n[..]) {
                    self.name = n;
                    return true;
                }
                if b == b'"' {
                    if let Some(i) = d.names.iter().position(|c| *c == self.name) {
                        self.chosen = i as i32;
                        self.seg = S_MID;
                        self.off = 0;
                        return true;
                    }
                }
                false
            }
            _ => {
                // S_ARGS
                let args = self.args.as_mut().unwrap();
                if !args.feed(b) {
                    return false;
                }
                if args.done() {
                    self.seg = S_TAIL;
                    self.off = 0;
                }
                true
            }
        }
    }
}

impl ByteFeed for ToolState {
    fn feed(&mut self, b: u8) -> bool {
        match self.phase {
            FREE => self.free(b),
            THINKING => self.thinking(b),
            CALL => self.call(b),
            ANSWER => self.answer.as_mut().unwrap().feed(b),
            _ => self.tag(b), // REQUIRE, START, AFTER
        }
    }
}

impl ByteAutomaton for ToolState {
    fn can_end(&self) -> bool {
        let d = &self.spec.0;
        match self.phase {
            FREE => !d.required || self.calls > 0,
            THINKING => !d.required && d.answer.is_none(),
            AFTER => true,
            ANSWER => self.answer.as_ref().unwrap().can_end_value(),
            _ => false, // REQUIRE, START, CALL
        }
    }

    fn done(&self) -> bool {
        self.phase == ANSWER && self.answer.as_ref().unwrap().done()
    }

    fn wide(&self) -> bool {
        if self.phase == CALL && self.seg == S_ARGS {
            self.args.as_ref().unwrap().wide()
        } else {
            self.phase == ANSWER && self.answer.as_ref().unwrap().wide()
        }
    }

    fn allows_special(&self) -> bool {
        self.phase == FREE || self.phase == THINKING
    }

    fn relaxed(&self) -> bool {
        self.phase == FREE || self.phase == THINKING
    }

    fn key(&self) -> Option<StateKey> {
        let mut k = KeyBuilder::new();
        match self.phase {
            CALL => {
                if self.seg == S_ARGS {
                    let sub = self.args.as_ref().unwrap().key()?;
                    k.bytes(b"args").int(self.chosen as i64).bytes(&sub);
                } else if self.seg == S_NAME {
                    k.bytes(b"name").bytes(&self.name);
                } else {
                    // (what follows the literal depends on the tool)
                    k.bytes(b"lit").int(self.seg as i64 * 1000 + self.off as i64).int(self.chosen as i64);
                }
            }
            ANSWER => {
                let sub = self.answer.as_ref().unwrap().key()?;
                k.bytes(b"answer").bytes(&sub);
            }
            FREE | THINKING => return None,
            _ => {
                k.bytes(b"tag")
                    .int(self.phase as i64 * 1000 + self.tag_len as i64 * 10 + self.tag_mask as i64)
                    .int(self.ws as i64)
                    .flag(self.thought);
            }
        }
        Some(k.finish())
    }
}

/// Constrained decoding of tool calls ([`Spec`]).
pub type ToolCallConstraint = ByteConstraint<ToolState>;

impl ToolCallConstraint {
    /// A constraint for one sequence. `prompt_in_think`: whether the prompt left a `<think>` block open (the output
    /// starts inside it).
    pub fn new(spec: &Spec, tokens: Arc<TokenTable>, prompt_in_think: bool) -> ToolCallConstraint {
        let mut s = ToolState::new(spec);
        if prompt_in_think {
            s.phase = THINKING;
        } else {
            s.after_thinking();
        }
        ByteConstraint::with_state(tokens, s, Some(spec.0.cache.clone()))
    }

    /// How many calls were completed so far.
    pub fn calls(&self) -> u32 {
        self.state.calls()
    }
}
