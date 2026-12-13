//! The schema half of `sampling/JsonConstraint.java`: `JsonConstraint.Schema` and its compiler.
//!
//! A compiled JSON schema, restricted to what the automaton enforces: `type` (object, array, string, number,
//! integer, boolean, null, or a list of them), `properties`, `required`, `additionalProperties` (boolean or a
//! schema), `items`, `enum`, `const`, `anyOf` / `oneOf` whose alternatives start differently (e.g. a string or
//! null: the first byte of the value picks the alternative), local `$ref` (`#`, `#/$defs/...`,
//! `#/definitions/...`, recursion allowed), `minItems` / `maxItems`, `minLength` / `maxLength` and OpenAPI's
//! `nullable`. Annotations (`title`, `description`, `default`, `examples`, `format`, ...) are ignored; any other
//! keyword is rejected by [`Schema::compile`], so that a schema is never silently enforced only in part.
//!
//! Java linked `Schema` objects by reference, with a placeholder per `$ref` so that a recursive schema is a cycle.
//! Here the nodes live in one arena (`Vec<Node>`) and refer to each other by index; a [`Schema`] is the arena plus
//! the root index. The compiler is recursive (depth = the schema's nesting, which the JSON parser caps at 256; a
//! `$ref` cycle is cut by the placeholder). Nothing at decoding time recurses over the schema except the bounded
//! `kinds` / `for_kind` walks over `anyOf` alternatives.

use jllm_base::javafmt::double_to_string;
use jllm_base::json::write as json_write;
use jllm_base::{Error, Result, Value};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

// value kinds, by the first byte of a value
pub(crate) const K_OBJECT: u32 = 1;
pub(crate) const K_ARRAY: u32 = 2;
pub(crate) const K_STRING: u32 = 4;
pub(crate) const K_NUMBER: u32 = 8;
pub(crate) const K_BOOLEAN: u32 = 16;
pub(crate) const K_NULL: u32 = 32;

// schema types
pub(crate) const T_OBJECT: u32 = 1;
pub(crate) const T_ARRAY: u32 = 2;
pub(crate) const T_STRING: u32 = 4;
pub(crate) const T_NUMBER: u32 = 8;
pub(crate) const T_INTEGER: u32 = 16;
pub(crate) const T_BOOLEAN: u32 = 32;
pub(crate) const T_NULL: u32 = 64;
pub(crate) const T_ANY: u32 = 127;

/// Index of the "any value" node every arena starts with (`JsonConstraint.ANY`).
pub(crate) const ANY: usize = 0;

/// How deep `kinds` / `for_kind` follow `anyOf` alternatives before giving up (Java overflowed its stack on an
/// alternative that contains itself; a cycle ends here with "no kinds").
const MAX_ALT_DEPTH: u32 = 256;

const SUPPORTED: &[&str] = &[
    "type", "properties", "required", "additionalProperties", "items", "enum", "const", "anyOf", "oneOf", "$ref",
    "$defs", "definitions", "minItems", "maxItems", "minLength", "maxLength", "nullable",
];
const IGNORED: &[&str] = &[
    "title", "description", "default", "examples", "$schema", "$id", "$comment", "format", "deprecated", "readOnly",
    "writeOnly", "strict", "name",
];

/// One schema node.
#[derive(Clone)]
pub(crate) struct Node {
    pub types: u32,
    /// Property schemas by encoded name (the bytes between the quotes, as the model must write them).
    pub properties: HashMap<Vec<u8>, usize>,
    /// Encoded names a closed object may use: its properties and required keys.
    pub key_names: Vec<Vec<u8>>,
    pub required: Vec<Vec<u8>>,
    pub additional: bool,
    pub additional_schema: Option<usize>, // None = anything
    pub items: Option<usize>,             // None = anything
    pub min_items: i32,
    pub max_items: i32,
    pub min_length: i32,
    pub max_length: i32,
    pub literals: Option<Vec<Arc<[u8]>>>, // enum / const in compact serialization
    pub alternatives: Option<Vec<usize>>, // anyOf / oneOf
    pub target: Option<usize>,            // $ref
}

impl Default for Node {
    fn default() -> Self {
        Node {
            types: T_ANY,
            properties: HashMap::new(),
            key_names: Vec::new(),
            required: Vec::new(),
            additional: true,
            additional_schema: None,
            items: None,
            min_items: 0,
            max_items: i32::MAX,
            min_length: 0,
            max_length: i32::MAX,
            literals: None,
            alternatives: None,
            target: None,
        }
    }
}

static NEXT_UID: AtomicU64 = AtomicU64::new(1);

/// The nodes of one compiled schema; `nodes[ANY]` is the "anything" node.
pub(crate) struct Arena {
    /// Unique per compiled schema: part of memoization keys (Java compared schemas by identity).
    pub uid: u64,
    pub nodes: Vec<Node>,
}

impl Arena {
    fn new(nodes: Vec<Node>) -> Arena {
        Arena { uid: NEXT_UID.fetch_add(1, Ordering::Relaxed), nodes }
    }

    /// Follows `$ref`s.
    pub fn resolve(&self, mut id: usize) -> usize {
        // (compile checked that no chain is longer than 64: `check_cycles`)
        let mut i = 0;
        while let Some(t) = self.nodes[id].target {
            id = t;
            i += 1;
            if i > 65 {
                break;
            }
        }
        id
    }

    /// The value kinds this schema can start with.
    pub fn kinds(&self, id: usize) -> u32 {
        self.kinds_at(id, 0)
    }

    fn kinds_at(&self, id: usize, depth: u32) -> u32 {
        if depth > MAX_ALT_DEPTH {
            return 0;
        }
        let s = &self.nodes[self.resolve(id)];
        if let Some(lits) = &s.literals {
            return lits.iter().fold(0, |k, l| k | kind_of(l[0]));
        }
        if let Some(alts) = &s.alternatives {
            return alts.iter().fold(0, |k, &a| k | self.kinds_at(a, depth + 1));
        }
        let t = s.types;
        (if t & T_OBJECT != 0 { K_OBJECT } else { 0 })
            | (if t & T_ARRAY != 0 { K_ARRAY } else { 0 })
            | (if t & T_STRING != 0 { K_STRING } else { 0 })
            | (if t & (T_NUMBER | T_INTEGER) != 0 { K_NUMBER } else { 0 })
            | (if t & T_BOOLEAN != 0 { K_BOOLEAN } else { 0 })
            | (if t & T_NULL != 0 { K_NULL } else { 0 })
    }

    /// The (resolved) schema a value starting with kind `k` is checked against, or `None` if none allows it.
    pub fn for_kind(&self, id: usize, k: u32) -> Option<usize> {
        self.for_kind_at(id, k, 0)
    }

    fn for_kind_at(&self, id: usize, k: u32, depth: u32) -> Option<usize> {
        if depth > MAX_ALT_DEPTH {
            return None;
        }
        let r = self.resolve(id);
        if let Some(alts) = &self.nodes[r].alternatives {
            return alts.iter().find_map(|&a| self.for_kind_at(a, k, depth + 1));
        }
        (self.kinds_at(r, depth) & k != 0).then_some(r)
    }
}

/// The kind of value a first byte starts (0 = none).
pub(crate) fn kind_of(b: u8) -> u32 {
    match b {
        b'{' => K_OBJECT,
        b'[' => K_ARRAY,
        b'"' => K_STRING,
        b't' | b'f' => K_BOOLEAN,
        b'n' => K_NULL,
        b'-' | b'0'..=b'9' => K_NUMBER,
        _ => 0,
    }
}

/// The schema types of value kinds (a number kind allows any number).
fn types_of(kinds: u32) -> u32 {
    (if kinds & K_OBJECT != 0 { T_OBJECT } else { 0 })
        | (if kinds & K_ARRAY != 0 { T_ARRAY } else { 0 })
        | (if kinds & K_STRING != 0 { T_STRING } else { 0 })
        | (if kinds & K_NUMBER != 0 { T_NUMBER | T_INTEGER } else { 0 })
        | (if kinds & K_BOOLEAN != 0 { T_BOOLEAN } else { 0 })
        | (if kinds & K_NULL != 0 { T_NULL } else { 0 })
}

/// A property name as the model must write it between the quotes: JSON escapes, otherwise raw UTF-8.
pub(crate) fn encode(name: &str) -> String {
    let w = json_write(&Value::Str(name.to_string()));
    w[1..w.len() - 1].to_string()
}

/// A compiled JSON schema (see the module docs). Cheap to clone; clones share one arena and so one identity for
/// memoization keys.
#[derive(Clone)]
pub struct Schema {
    pub(crate) arena: Arc<Arena>,
    pub(crate) root: usize,
}

impl Schema {
    /// Any JSON value.
    pub fn any() -> Schema {
        Schema { arena: Arc::new(Arena::new(vec![Node::default()])), root: ANY }
    }

    /// Any JSON object (`response_format: json_object`).
    pub fn any_object() -> Schema {
        let node = Node { types: T_OBJECT, ..Node::default() };
        Schema { arena: Arc::new(Arena::new(vec![Node::default(), node])), root: 1 }
    }

    /// Compiles a schema strictly: an unsupported keyword or a malformed schema is an error naming the problem.
    pub fn compile(schema: &Value) -> Result<Schema> {
        Self::compile_with(schema, false)
    }

    /// Compiles a schema. `lenient` is for schemas the client did not write for us (tool parameters): a keyword the
    /// automaton cannot enforce (`pattern`, `minimum`, `allOf`, ...) is ignored instead of rejected, as are tuple
    /// `items`, non-local `$ref`s and unknown types (they allow anything), and `anyOf` / `oneOf` alternatives of the
    /// same JSON type are merged into that type: the constraint is then looser than the schema, never stricter.
    pub fn compile_with(schema: &Value, lenient: bool) -> Result<Schema> {
        let mut c = Compiler {
            root: schema,
            refs: HashMap::new(),
            nodes: vec![Node::default()], // ANY
            checks: Vec::new(),
            lenient,
        };
        let root = c.new_node(); // registered first, so that a "$ref": "#" inside finds it
        c.refs.insert("#".to_string(), root);
        let t = c.compile(schema, "#")?;
        c.nodes[root].target = Some(t);
        let checks = std::mem::take(&mut c.checks);
        let mut arena = Arena::new(c.nodes);
        for ch in checks {
            ch.run(&mut arena, lenient)?; // with every $ref filled in
        }
        for id in 0..arena.nodes.len() {
            check_cycle(&arena, id)?;
        }
        Ok(Schema { arena: Arc::new(arena), root })
    }

    /// The value kinds this schema can start with.
    pub fn kinds(&self) -> u32 {
        self.arena.kinds(self.root)
    }

    /// Whether `other` is the same compiled schema (the Java `==`).
    pub fn same(&self, other: &Schema) -> bool {
        Arc::ptr_eq(&self.arena, &other.arena) && self.root == other.root
    }
}

/// Java threw `IllegalStateException("a $ref cycle without content")` at the first use of such a schema; the Rust
/// compiler reports it up front.
fn check_cycle(arena: &Arena, mut id: usize) -> Result<()> {
    let mut i = 0;
    while let Some(t) = arena.nodes[id].target {
        if i > 64 {
            return Err(Error::invalid("a $ref cycle without content"));
        }
        id = t;
        i += 1;
    }
    Ok(())
}

/// A deferred check of an `anyOf` / `oneOf` (an alternative may be a `$ref` that is not filled in yet).
struct AltCheck {
    node: usize,
    alt: Vec<usize>,
    explicit: bool,
    key: &'static str,
    path: String,
}

impl AltCheck {
    fn run(&self, arena: &mut Arena, lenient: bool) -> Result<()> {
        let mut seen = 0u32;
        for &a in &self.alt {
            let k = arena.kinds(a);
            if k & seen != 0 && lenient {
                // merge: any value of the alternatives' types
                let all = self.alt.iter().fold(0, |x, &b| x | arena.kinds(b));
                let t = types_of(all);
                let s = &mut arena.nodes[self.node];
                s.alternatives = None;
                s.types = if self.explicit && s.types & t != 0 { s.types & t } else { t };
                return Ok(());
            }
            if k & seen != 0 {
                return Err(Error::invalid(format!(
                    "'{}' at {}: the alternatives must differ in JSON type (object, array, string, number, boolean, null), e.g. a string or null; overlapping alternatives are not supported",
                    self.key, self.path
                )));
            }
            seen |= k;
        }
        Ok(())
    }
}

/// One compilation: the root document, the `$ref` targets so far, the checks to run at the end.
struct Compiler<'a> {
    root: &'a Value,
    refs: HashMap<String, usize>,
    nodes: Vec<Node>,
    checks: Vec<AltCheck>,
    lenient: bool,
}

/// `m.get(key)` with JSON `null` read as absent, as Java's `Map.get` returning `null` does.
fn get_nn<'a>(m: &'a indexmap::IndexMap<String, Value>, key: &str) -> Option<&'a Value> {
    m.get(key).filter(|v| !v.is_null())
}

/// `String.valueOf(Object)` for the values a schema may hold where a string is expected.
fn value_of(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Long(n) => n.to_string(),
        Value::Double(d) => double_to_string(*d),
        Value::Float(f) => jllm_base::javafmt::float_to_string(*f),
        Value::Str(s) => s.clone(),
        other => json_write(other),
    }
}

fn as_list<'a>(m: &'a indexmap::IndexMap<String, Value>, key: &str, path: &str) -> Result<&'a Vec<Value>> {
    match m.get(key) {
        Some(Value::Array(l)) => Ok(l),
        _ => Err(Error::invalid(format!("'{key}' at {path} must be an array"))),
    }
}

fn count(m: &indexmap::IndexMap<String, Value>, key: &str, def: i32, path: &str) -> Result<i32> {
    let Some(v) = get_nn(m, key) else { return Ok(def) };
    let d = match v {
        Value::Long(n) => *n as f64,
        Value::Double(d) => *d,
        Value::Float(f) => f64::from(*f),
        _ => return Err(Error::invalid(format!("'{key}' at {path} must be a non-negative integer"))),
    };
    if d < 0.0 || d != d.round_ties_even() {
        return Err(Error::invalid(format!("'{key}' at {path} must be a non-negative integer")));
    }
    let n = match v {
        Value::Long(n) => *n,
        _ => d as i64,
    };
    Ok(n.min(i32::MAX as i64) as i32)
}

/// Resolves a local reference: `#`, or a JSON pointer such as `#/$defs/Address`.
fn pointer<'a>(root: &'a Value, r: &str) -> Result<&'a Value> {
    if !r.starts_with('#') {
        return Err(Error::invalid(format!("only local '$ref's (starting with #) are supported: {r}")));
    }
    let mut node = root;
    for part in r[1..].split('/') {
        if part.is_empty() {
            continue;
        }
        let key = part.replace("~1", "/").replace("~0", "~");
        match node.get(&key).filter(|v| !v.is_null()) {
            Some(n) => node = n,
            None => return Err(Error::invalid(format!("'$ref' {r} points nowhere"))),
        }
    }
    Ok(node)
}

impl Compiler<'_> {
    fn new_node(&mut self) -> usize {
        self.nodes.push(Node::default());
        self.nodes.len() - 1
    }

    fn compile(&mut self, node: &Value, path: &str) -> Result<usize> {
        let lenient = self.lenient;
        if matches!(node, Value::Bool(true)) || (lenient && !matches!(node, Value::Object(_))) {
            return Ok(self.new_node()); // any()
        }
        let Value::Object(m) = node else {
            return Err(Error::invalid(format!("JSON schema at {path} must be an object")));
        };
        if !lenient {
            for k in m.keys() {
                if !SUPPORTED.contains(&k.as_str()) && !IGNORED.contains(&k.as_str()) {
                    let sorted: BTreeSet<&str> = SUPPORTED.iter().copied().collect();
                    return Err(Error::invalid(format!(
                        "JSON schema keyword '{k}' (at {path}) is not supported; supported: {}",
                        sorted.into_iter().collect::<Vec<_>>().join(", ")
                    )));
                }
            }
        }
        if let Some(Value::Str(r)) = m.get("$ref") {
            if let Some(&t) = self.refs.get(r.as_str()) {
                return Ok(t);
            }
            let target = match pointer(self.root, r) {
                Ok(t) => t,
                Err(e) => {
                    if lenient {
                        return Ok(self.new_node());
                    }
                    return Err(e);
                }
            };
            let t = self.new_node(); // placeholder first: a recursive reference finds it
            self.refs.insert(r.clone(), t);
            let c = self.compile(target, r)?;
            self.nodes[t].target = Some(c);
            return Ok(t);
        } else if m.contains_key("$ref") {
            return Err(Error::invalid(format!("'$ref' at {path} must be a string")));
        }
        let sid = self.new_node();
        let mut s = Node::default();
        let mut typed = false;
        let type_v = get_nn(m, "type");
        if let Some(type_v) = type_v {
            s.types = 0;
            let one = [type_v.clone()];
            let items: &[Value] = match type_v {
                Value::Array(l) => l,
                _ => &one,
            };
            for t in items {
                let name = value_of(t);
                s.types |= match name.as_str() {
                    "object" => T_OBJECT,
                    "array" => T_ARRAY,
                    "string" => T_STRING,
                    "number" => T_NUMBER,
                    "integer" => T_INTEGER,
                    "boolean" => T_BOOLEAN,
                    "null" => T_NULL,
                    _ => {
                        if lenient {
                            T_ANY
                        } else {
                            return Err(Error::invalid(format!("unknown JSON schema type '{name}' at {path}")));
                        }
                    }
                };
            }
            typed = true;
        }
        if m.contains_key("enum") || m.contains_key("const") {
            let values: Vec<&Value> = if m.contains_key("const") {
                vec![&m["const"]]
            } else {
                as_list(m, "enum", path)?.iter().collect()
            };
            if values.is_empty() {
                return Err(Error::invalid(format!("'enum' at {path} is empty")));
            }
            s.literals = Some(values.iter().map(|v| Arc::from(json_write(v).into_bytes())).collect());
            typed = true;
        }
        let mut pending: Vec<AltCheck> = Vec::new();
        for key in ["anyOf", "oneOf"] {
            if m.contains_key(key) {
                let alts = as_list(m, key, path)?;
                if alts.is_empty() {
                    return Err(Error::invalid(format!("'{key}' at {path} is empty")));
                }
                let mut alt = Vec::with_capacity(alts.len());
                for (i, a) in alts.iter().enumerate() {
                    alt.push(self.compile(a, &format!("{path}/{key}/{i}"))?);
                }
                s.alternatives = Some(alt.clone());
                pending.push(AltCheck { node: sid, alt, explicit: type_v.is_some(), key: if key == "anyOf" { "anyOf" } else { "oneOf" }, path: path.to_string() });
                typed = true;
            }
        }
        if matches!(m.get("nullable"), Some(Value::Bool(true))) {
            s.types |= T_NULL;
        }
        let props = match m.get("properties") {
            Some(Value::Object(p)) => Some(p),
            _ => None,
        };
        if m.contains_key("properties") && props.is_none() {
            return Err(Error::invalid(format!("'properties' at {path} must be an object")));
        }
        let mut names: Vec<String> = Vec::new(); // (a LinkedHashSet: insertion order, no duplicates)
        let add_name = |names: &mut Vec<String>, n: String| {
            if !names.contains(&n) {
                names.push(n);
            }
        };
        if let Some(props) = props {
            let mut p = HashMap::new();
            for (k, v) in props {
                let c = self.compile(v, &format!("{path}/properties/{k}"))?;
                p.insert(encode(k).into_bytes(), c);
                add_name(&mut names, k.clone());
            }
            s.properties = p;
        }
        if m.contains_key("required") {
            let req = as_list(m, "required", path)?;
            for r in req {
                let n = value_of(r);
                s.required.push(encode(&n).into_bytes());
                add_name(&mut names, n);
            }
        }
        s.key_names = names.iter().map(|n| encode(n).into_bytes()).collect();
        let add = get_nn(m, "additionalProperties");
        match add {
            Some(Value::Bool(b)) => s.additional = *b,
            Some(a) => s.additional_schema = Some(self.compile(a, &format!("{path}/additionalProperties"))?),
            None => {}
        }
        if m.contains_key("items") {
            if matches!(m.get("items"), Some(Value::Array(_))) {
                if !lenient {
                    return Err(Error::invalid(format!("tuple 'items' (an array of schemas) at {path} is not supported")));
                }
            } else {
                let it = m.get("items").unwrap();
                s.items = Some(self.compile(it, &format!("{path}/items"))?);
            }
        }
        s.min_items = count(m, "minItems", 0, path)?;
        s.max_items = count(m, "maxItems", i32::MAX, path)?;
        s.min_length = count(m, "minLength", 0, path)?;
        s.max_length = count(m, "maxLength", i32::MAX, path)?;
        if !typed {
            // no type: infer it from the keywords, as people write {"properties": ...} for an object
            if props.is_some() || m.contains_key("required") || add.is_some() {
                s.types = T_OBJECT;
            } else if m.contains_key("items") || m.contains_key("minItems") || m.contains_key("maxItems") {
                s.types = T_ARRAY;
            } else if m.contains_key("minLength") || m.contains_key("maxLength") {
                s.types = T_STRING;
            }
        }
        if s.types == 0 {
            return Err(Error::invalid(format!("'type' at {path} is empty")));
        }
        self.nodes[sid] = s;
        self.checks.extend(pending);
        Ok(sid)
    }
}
