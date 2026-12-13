//! Port of `sampling/JsonConstraint.java` (the automaton and the constraint; the schema is in [`super::schema`]).
//!
//! Constrained decoding for JSON output (OpenAI `response_format`): a token is allowed only when the output with
//! its bytes appended is still the prefix of a JSON value that matches the [`Schema`]. The check runs a byte-level
//! pushdown automaton (a stack of frames: object, array, string, number, literal) on a copy of the current state,
//! so testing a candidate costs a copy of a few frames plus one step per byte; when the sampler has to look beyond
//! its top candidates the whole allowed set is computed with the vocabulary trie ([`ByteConstraint`]). Once the
//! value is complete nothing more is allowed (`must_end`); a top-level number may end at any digit (`can_end`).
//!
//! Whitespace between tokens is allowed but capped at one newline and [`MAX_WS`] bytes in a row (enough for
//! pretty-printing): under a constraint a model that would rather write prose otherwise happily emits blank lines
//! forever. Strings must be valid UTF-8 without raw control characters; escapes are checked (a `u` escape needs
//! four hex digits).
//!
//! The decoding state is a heap `Vec<Frame>` driven by a loop; nesting depth is limited by memory only, as in
//! Java. A key frame's `owner` pointer of Java is implicit: a key string always sits right above its object.
//! Object keys are compared as bytes (Java compared `new String(bytes, UTF_8)`, which would also conflate two
//! different malformed byte sequences; only well-formed keys can name a property either way).

use super::byte_constraint::{ByteAutomaton, ByteConstraint, KeyBuilder, MaskCache, StateKey};
use super::schema::{
    kind_of, Arena, Schema, ANY, K_ARRAY, K_BOOLEAN, K_NULL, K_OBJECT, K_STRING, T_NUMBER,
};
use super::table::TokenTable;
use super::trie::ByteFeed;
use std::sync::Arc;

/// Longest run of whitespace allowed between JSON tokens.
pub const MAX_WS: u32 = 64;

const F_VALUE: u8 = 0;
const F_OBJECT: u8 = 1;
const F_ARRAY: u8 = 2;
const F_STRING: u8 = 3;
const F_NUMBER: u8 = 4;
const F_LITERAL: u8 = 5;
/// Object / array phases: after the opening bracket, after a comma, after a key, inside a value, after a value.
const P_OPEN: u8 = 0;
const P_NEXT: u8 = 1;
const P_COLON: u8 = 2;
const P_VALUE: u8 = 3;
const P_AFTER: u8 = 4;
/// Number states (JSON grammar).
const N_START: u8 = 0;
const N_MINUS: u8 = 1;
const N_ZERO: u8 = 2;
const N_INT: u8 = 3;
const N_DOT: u8 = 4;
const N_FRAC: u8 = 5;
const N_E: u8 = 6;
const N_ESIGN: u8 = 7;
const N_EXP: u8 = 8;
const OK: u8 = 0;
const FAIL: u8 = 1;
const AGAIN: u8 = 2;

type Name = Arc<[u8]>;

#[derive(Clone)]
struct Frame {
    kind: u8,
    schema: Option<usize>,
    phase: u8,
    seen: Option<Arc<Vec<Name>>>, // object: the encoded keys so far
    key: Option<Name>,            // object: the key whose value comes next
    count: i32,                   // array: items so far; string: characters so far
    esc: i32,                     // string: 0, -1 right after a backslash, k > 0 = hex digits still due
    cont: i32,                    // string: UTF-8 continuation bytes still due
    is_key: bool,                 // key string: its object is the frame below
    buf: Vec<u8>,                 // key string: the bytes so far
    num: u8,                      // number state
    integer: bool,
    lits: Vec<Name>, // literal: the candidates still matching
    pos: usize,
}

impl Frame {
    fn new(kind: u8) -> Frame {
        Frame {
            kind,
            schema: None,
            phase: 0,
            seen: None,
            key: None,
            count: 0,
            esc: 0,
            cont: 0,
            is_key: false,
            buf: Vec::new(),
            num: 0,
            integer: false,
            lits: Vec::new(),
            pos: 0,
        }
    }

    fn seen_contains(&self, name: &[u8]) -> bool {
        self.seen.as_ref().is_some_and(|s| s.iter().any(|x| &x[..] == name))
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\t' | b'\r')
}

fn number_complete(f: &Frame) -> bool {
    matches!(f.num, N_ZERO | N_INT | N_FRAC | N_EXP)
}

/// The automaton's state: a stack of frames. In **canonical** mode (tool-call arguments) the whitespace is fixed to
/// what Python's `json.dumps` writes, the format the chat templates render tool calls in: one space after every `:`
/// and `,` between tokens, none anywhere else (`{"a": 1, "b": [1, 2]}`). The model loses nothing (it was trained on
/// that layout) and the structure between values becomes a single possible byte sequence, which jump-forward can
/// append without sampling.
#[derive(Clone)]
pub struct JsonState {
    arena: Arc<Arena>,
    core: Core,
}

#[derive(Clone)]
struct Core {
    stack: Vec<Frame>,
    ws: u32,
    nl: u32, // newlines in the current whitespace run
    canonical: bool,
    need_space: bool, // canonical: the byte after a structural ':' or ',' must be a space
}

impl JsonState {
    /// The start state of a value of `schema`.
    pub fn start(schema: &Schema, canonical: bool) -> JsonState {
        let mut core = Core { stack: Vec::with_capacity(8), ws: 0, nl: 0, canonical, need_space: false };
        core.stack.push(Core::value(schema.root));
        JsonState { arena: schema.arena.clone(), core }
    }

    /// Whether the output is complete as it stands (a top-level number or literal may end at any point).
    pub fn can_end_value(&self) -> bool {
        self.core.can_end_value()
    }
}

impl ByteFeed for JsonState {
    fn feed(&mut self, b: u8) -> bool {
        self.core.feed(&self.arena, b)
    }
}

impl ByteAutomaton for JsonState {
    fn can_end(&self) -> bool {
        self.core.can_end_value()
    }

    fn done(&self) -> bool {
        self.core.stack.is_empty()
    }

    /// Inside a string value, or a key of an object that takes any key.
    fn wide(&self) -> bool {
        let st = &self.core.stack;
        let Some(f) = st.last() else { return false };
        f.kind == F_STRING && (!f.is_key || self.arena.nodes[st[st.len() - 2].schema.unwrap()].additional)
    }

    /// The whole stack: kinds, schemas (by identity), phases, keys seen, partial key bytes, counters. Literal
    /// frames (enum matching in progress) are not memoized.
    fn key(&self) -> Option<StateKey> {
        let c = &self.core;
        let mut k = KeyBuilder::new();
        k.int(self.arena.uid as i64).flag(c.canonical).flag(c.need_space).int(c.ws as i64).int(c.nl as i64);
        for f in &c.stack {
            if f.kind == F_LITERAL {
                return None;
            }
            k.int(f.kind as i64);
            k.int(f.schema.map_or(-1, |s| s as i64));
            k.int(f.phase as i64);
            match &f.seen {
                Some(s) => {
                    k.int(s.len() as i64);
                    for n in s.iter() {
                        k.bytes(n);
                    }
                }
                None => {
                    k.int(0);
                }
            }
            k.bytes(f.key.as_deref().unwrap_or(&[]));
            // (a count without limits does not change what is allowed)
            let counted = match f.schema.map(|s| &self.arena.nodes[s]) {
                Some(fs) if f.kind == F_STRING && !f.is_key => fs.min_length > 0 || fs.max_length < i32::MAX,
                Some(fs) => f.kind == F_ARRAY && (fs.min_items > 0 || fs.max_items < i32::MAX),
                None => false,
            };
            k.int(if counted { f.count as i64 } else { 0 });
            k.int((f.esc * 8 + f.cont) as i64);
            k.bytes(&f.buf);
            k.int((f.num * 2 + f.integer as u8) as i64);
        }
        Some(k.finish())
    }
}

impl Core {
    fn value(schema: usize) -> Frame {
        let mut f = Frame::new(F_VALUE);
        f.schema = Some(schema);
        f
    }

    fn top(&mut self) -> &mut Frame {
        self.stack.last_mut().unwrap()
    }

    fn feed(&mut self, arena: &Arena, b: u8) -> bool {
        if self.need_space {
            if b != b' ' {
                return false;
            }
            self.need_space = false;
            return true;
        }
        loop {
            let Some(f) = self.stack.last() else {
                return false; // the value is complete: nothing may follow
            };
            let r = match f.kind {
                F_VALUE => self.start_value(arena, b),
                F_OBJECT => self.object(arena, b),
                F_ARRAY => self.array(arena, b),
                F_STRING => self.string(arena, b),
                F_NUMBER => self.number(b),
                _ => self.literal(b),
            };
            if r != AGAIN {
                return r == OK;
            }
        }
    }

    /// Whitespace between tokens: at most one newline and [`MAX_WS`] bytes in a row (indentation fits).
    fn whitespace(&mut self, b: u8) -> u8 {
        if self.canonical {
            return FAIL; // (the one space after ':' and ',' is taken in feed)
        }
        if b == b'\n' {
            self.nl += 1;
            if self.nl > 1 {
                return FAIL;
            }
        }
        self.ws += 1;
        if self.ws > MAX_WS { FAIL } else { OK }
    }

    /// A value ended: its frame is gone, the container (if any) moves past it.
    fn value_done(&mut self) {
        if let Some(p) = self.stack.last_mut() {
            if p.kind == F_ARRAY {
                p.count += 1;
            }
            p.phase = P_AFTER;
        }
    }

    fn pop(&mut self) {
        self.stack.pop();
    }

    fn start_value(&mut self, arena: &Arena, b: u8) -> u8 {
        if is_ws(b) {
            return self.whitespace(b);
        }
        self.ws = 0;
        self.nl = 0;
        let sid = arena.resolve(self.top().schema.unwrap());
        let s = &arena.nodes[sid];
        let k = kind_of(b);
        let mut a = sid;
        let mut lits: Option<Vec<Name>> = s.literals.clone();
        if lits.is_none() {
            if k == 0 {
                return FAIL;
            }
            match arena.for_kind(sid, k) {
                Some(x) => a = x,
                None => return FAIL,
            }
            lits = arena.nodes[a].literals.clone();
        }
        if lits.is_none() && k == K_BOOLEAN {
            lits = Some(vec![Arc::from(&b"true"[..]), Arc::from(&b"false"[..])]);
        } else if lits.is_none() && k == K_NULL {
            lits = Some(vec![Arc::from(&b"null"[..])]);
        }
        if let Some(lits) = lits {
            let matching: Vec<Name> = lits.into_iter().filter(|l| l[0] == b).collect();
            if matching.is_empty() {
                return FAIL;
            }
            let f = self.top();
            f.kind = F_LITERAL;
            f.lits = matching;
            f.pos = 1;
            self.settle_literal();
            return OK;
        }
        let f = self.top();
        f.schema = Some(a);
        match k {
            K_OBJECT => {
                f.kind = F_OBJECT;
                f.phase = P_OPEN;
            }
            K_ARRAY => {
                f.kind = F_ARRAY;
                f.phase = P_OPEN;
            }
            K_STRING => f.kind = F_STRING,
            _ => {
                // number
                f.kind = F_NUMBER;
                f.integer = arena.nodes[a].types & T_NUMBER == 0;
                f.num = N_START;
                return self.number(b);
            }
        }
        OK
    }

    /// Pops a literal that is complete and cannot go on; one that could (enum 1 and 12) waits for the next byte.
    fn settle_literal(&mut self) {
        let f = self.top();
        let complete = f.lits.iter().any(|l| l.len() == f.pos);
        let longer = f.lits.iter().any(|l| l.len() > f.pos);
        if complete && !longer {
            self.pop();
            self.value_done();
        }
    }

    fn literal(&mut self, b: u8) -> u8 {
        let f = self.top();
        let pos = f.pos;
        let complete = f.lits.iter().any(|l| l.len() == pos);
        let matching: Vec<Name> = f.lits.iter().filter(|l| l.len() > pos && l[pos] == b).cloned().collect();
        if !matching.is_empty() {
            f.lits = matching;
            f.pos += 1;
            self.settle_literal();
            return OK;
        }
        if complete {
            self.pop();
            self.value_done();
            return AGAIN;
        }
        FAIL
    }

    fn object(&mut self, arena: &Arena, b: u8) -> u8 {
        let top = self.stack.len() - 1;
        let s = &arena.nodes[self.stack[top].schema.unwrap()];
        let phase = self.stack[top].phase;
        if phase == P_COLON {
            if is_ws(b) {
                return self.whitespace(b);
            }
            self.ws = 0;
            self.nl = 0;
            if b != b':' {
                return FAIL;
            }
            self.need_space = self.canonical;
            self.stack[top].phase = P_VALUE;
            let key = self.stack[top].key.clone().unwrap_or_else(|| Arc::from(&[][..]));
            let v = s.properties.get(&key[..]).copied().or(s.additional_schema).unwrap_or(ANY);
            self.stack.push(Self::value(v));
            return OK;
        }
        if is_ws(b) {
            return self.whitespace(b);
        }
        self.ws = 0;
        self.nl = 0;
        if phase == P_AFTER {
            if b == b',' {
                if !self.can_add_key(arena, top) {
                    return FAIL;
                }
                self.need_space = self.canonical;
                self.stack[top].phase = P_NEXT;
                return OK;
            }
            return if b == b'}' { self.close(arena, top) } else { FAIL };
        }
        if b == b'"' {
            if !self.can_add_key(arena, top) {
                return FAIL;
            }
            let mut k = Frame::new(F_STRING);
            k.is_key = true;
            k.buf = Vec::with_capacity(16);
            self.stack.push(k);
            return OK;
        }
        if b == b'}' && phase == P_OPEN { self.close(arena, top) } else { FAIL }
    }

    fn close(&mut self, arena: &Arena, top: usize) -> u8 {
        let s = &arena.nodes[self.stack[top].schema.unwrap()];
        for r in &s.required {
            if !self.stack[top].seen_contains(r) {
                return FAIL;
            }
        }
        self.pop();
        self.value_done();
        OK
    }

    fn can_add_key(&self, arena: &Arena, top: usize) -> bool {
        let f = &self.stack[top];
        let s = &arena.nodes[f.schema.unwrap()];
        if s.additional {
            return true;
        }
        s.key_names.iter().any(|n| !f.seen_contains(n))
    }

    fn array(&mut self, arena: &Arena, b: u8) -> u8 {
        let top = self.stack.len() - 1;
        let s = &arena.nodes[self.stack[top].schema.unwrap()];
        if is_ws(b) {
            return self.whitespace(b);
        }
        let phase = self.stack[top].phase;
        if phase == P_AFTER {
            self.ws = 0;
            self.nl = 0;
            if b == b',' {
                if self.stack[top].count >= s.max_items {
                    return FAIL;
                }
                self.need_space = self.canonical;
                self.stack[top].phase = P_NEXT;
                return OK;
            }
            return if b == b']' { self.close_array(arena, top) } else { FAIL };
        }
        if b == b']' && phase == P_OPEN {
            self.ws = 0;
            self.nl = 0;
            return self.close_array(arena, top);
        }
        if self.stack[top].count >= s.max_items {
            return FAIL;
        }
        self.stack[top].phase = P_VALUE;
        self.stack.push(Self::value(s.items.unwrap_or(ANY)));
        AGAIN // the value frame takes this byte
    }

    fn close_array(&mut self, arena: &Arena, top: usize) -> u8 {
        let s = &arena.nodes[self.stack[top].schema.unwrap()];
        if self.stack[top].count < s.min_items {
            return FAIL;
        }
        self.pop();
        self.value_done();
        OK
    }

    fn string(&mut self, arena: &Arena, b: u8) -> u8 {
        let top = self.stack.len() - 1;
        let key = self.stack[top].is_key;
        let f = &mut self.stack[top];
        if f.esc < 0 {
            // right after a backslash
            if b == b'u' {
                f.esc = 4;
            } else if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                f.esc = 0;
            } else {
                return FAIL;
            }
            return if key { self.key_byte(arena, b) } else { OK };
        }
        if f.esc > 0 {
            if !b.is_ascii_hexdigit() {
                return FAIL;
            }
            f.esc -= 1;
            return if key { self.key_byte(arena, b) } else { OK };
        }
        if f.cont > 0 {
            if b & 0xC0 != 0x80 {
                return FAIL;
            }
            f.cont -= 1;
            return if key { self.key_byte(arena, b) } else { OK };
        }
        if b == b'"' {
            return if key { self.key_done(arena) } else { self.end_string(arena) };
        }
        if b < 0x20 {
            return FAIL; // raw control characters must be escaped
        }
        if b >= 0x80 {
            if (0xC2..=0xDF).contains(&b) {
                f.cont = 1;
            } else if (0xE0..=0xEF).contains(&b) {
                f.cont = 2;
            } else if (0xF0..=0xF4).contains(&b) {
                f.cont = 3;
            } else {
                return FAIL;
            }
        }
        if b == b'\\' {
            f.esc = -1;
        }
        if !key {
            f.count += 1; // a character starts here (a lead byte or an escape)
            if f.count > arena.nodes[f.schema.unwrap()].max_length {
                return FAIL;
            }
        }
        if key { self.key_byte(arena, b) } else { OK }
    }

    fn end_string(&mut self, arena: &Arena) -> u8 {
        let f = self.top();
        if f.count < arena.nodes[f.schema.unwrap()].min_length {
            return FAIL;
        }
        self.pop();
        self.value_done();
        OK
    }

    /// Appends a byte of an object key; a closed object only takes a prefix of one of its unused names.
    fn key_byte(&mut self, arena: &Arena, b: u8) -> u8 {
        let top = self.stack.len() - 1;
        self.stack[top].buf.push(b);
        let (rest, kf) = self.stack.split_at(top);
        let owner = &rest[top - 1];
        let buf = &kf[0].buf;
        let s = &arena.nodes[owner.schema.unwrap()];
        if s.additional {
            return OK;
        }
        for n in &s.key_names {
            if n.len() >= buf.len() && n[..buf.len()] == buf[..] && !owner.seen_contains(n) {
                return OK;
            }
        }
        FAIL
    }

    fn key_done(&mut self, arena: &Arena) -> u8 {
        let top = self.stack.len() - 1;
        let name: Name = Arc::from(&self.stack[top].buf[..]);
        let o = &self.stack[top - 1];
        if o.seen_contains(&name) {
            return FAIL; // no duplicate keys
        }
        let s = &arena.nodes[o.schema.unwrap()];
        if !s.additional && !s.key_names.iter().any(|n| n[..] == name[..]) {
            return FAIL;
        }
        self.pop();
        let o = self.top();
        Arc::make_mut(o.seen.get_or_insert_with(|| Arc::new(Vec::new()))).push(name.clone());
        o.key = Some(name);
        o.phase = P_COLON;
        OK
    }

    fn number(&mut self, b: u8) -> u8 {
        let f = self.top();
        let digit = b.is_ascii_digit();
        let e = (b == b'e' || b == b'E') && !f.integer;
        let next: i32 = match f.num {
            N_START => {
                if b == b'-' {
                    N_MINUS as i32
                } else if b == b'0' {
                    N_ZERO as i32
                } else if digit {
                    N_INT as i32
                } else {
                    -1
                }
            }
            N_MINUS => {
                if b == b'0' {
                    N_ZERO as i32
                } else if digit {
                    N_INT as i32
                } else {
                    -1
                }
            }
            N_ZERO => {
                if b == b'.' && !f.integer {
                    N_DOT as i32
                } else if e {
                    N_E as i32
                } else {
                    -1
                }
            }
            N_INT => {
                if digit {
                    N_INT as i32
                } else if b == b'.' && !f.integer {
                    N_DOT as i32
                } else if e {
                    N_E as i32
                } else {
                    -1
                }
            }
            N_DOT => {
                if digit {
                    N_FRAC as i32
                } else {
                    -1
                }
            }
            N_FRAC => {
                if digit {
                    N_FRAC as i32
                } else if e {
                    N_E as i32
                } else {
                    -1
                }
            }
            N_E => {
                if b == b'+' || b == b'-' {
                    N_ESIGN as i32
                } else if digit {
                    N_EXP as i32
                } else {
                    -1
                }
            }
            N_ESIGN | N_EXP if digit => N_EXP as i32,
            _ => -1,
        };
        if next >= 0 {
            f.num = next as u8;
            return OK;
        }
        if number_complete(f) {
            // the byte after a number belongs to its container
            self.pop();
            self.value_done();
            return AGAIN;
        }
        FAIL
    }

    fn can_end_value(&self) -> bool {
        match self.stack.len() {
            0 => true,
            1 => {
                let f = &self.stack[0];
                match f.kind {
                    F_NUMBER => number_complete(f),
                    F_LITERAL => f.lits.iter().any(|l| l.len() == f.pos),
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

/// Constrained decoding of JSON against a [`Schema`].
pub type JsonConstraint = ByteConstraint<JsonState>;

impl JsonConstraint {
    /// A constraint for one sequence. `tokens` is the vocabulary's [`TokenTable`]; `cache` the memoized masks
    /// shared by the constraints of this schema (`None`: this sequence's own).
    pub fn new(schema: &Schema, tokens: Arc<TokenTable>, cache: Option<MaskCache>) -> JsonConstraint {
        ByteConstraint::with_state(tokens, JsonState::start(schema, false), cache)
    }

    /// With the fixed `json.dumps` whitespace of tool-call arguments (see [`JsonState`]).
    pub fn new_canonical(schema: &Schema, tokens: Arc<TokenTable>, cache: Option<MaskCache>) -> JsonConstraint {
        ByteConstraint::with_state(tokens, JsonState::start(schema, true), cache)
    }
}
