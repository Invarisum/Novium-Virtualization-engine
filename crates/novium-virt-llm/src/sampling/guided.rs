//! Guided / constrained decoding for the sampling loop.
//!
//! This module exposes two constraint modes and a token-level mask that can be
//! applied directly to a logit vector before sampling:
//!
//! * [`GuidedMode::Json`] — a pragmatic, token-by-token JSON grammar driven by
//!   a *simple* JSON Schema. Supported schema keys: `type` (`object`, `array`,
//!   `string`, `number`, `integer`, `boolean`, `null`), `properties`,
//!   `required`, `items` and `enum`. The grammar understands objects, arrays,
//!   strings (including escaped characters), numbers, `true`/`false`/`null`,
//!   quoted keys from `properties`, and enumerations. Keys are restricted to
//!   declared `properties` when the schema declares any, and `required` keys
//!   must be emitted before an object may close. Enum values may be strings,
//!   numbers or literals; string enums are matched character by character so
//!   tokenizers that split the opening quote still work.
//!
//! * [`GuidedMode::Regex`] — a Thompson NFA over characters for a useful
//!   subset of regular expressions: literals, `.`, character classes
//!   (`[a-z]`, `[^...]`, ranges), the escapes `\d \D \w \W \s \S` plus the
//!   common control/escaped-metacharacter forms, quantifiers `* + ? {m} {m,} {m,n}`,
//!   alternation `|`, anchors `^ $`, and groups `(...)` (including `(?:...)`).
//!   `^` is enforced against the absolute character offset; `$` is treated as
//!   a zero-width, always-satisfiable assertion (a soft end anchor). Anything
//!   outside this subset — lookaround, backreferences, lazy quantifiers,
//!   unsupported escapes — is rejected with an error at construction time.
//!
//! Both modes implement "prefix acceptance": a candidate token is allowed when
//! every one of its characters can be consumed while the underlying automaton
//! is still on a viable path, so partial tokens such as `tr` for `true` are
//! accepted. This is intentionally pragmatic rather than exhaustive — the
//! goal is correct, dependency-free guidance for common schemas and patterns.

use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// The constraint used by a [`GuidedState`].
#[derive(Debug, Clone)]
pub enum GuidedMode {
    /// A JSON Schema document (serialized as a string).
    Json(String),
    /// A regular-expression pattern.
    Regex(String),
    /// An EBNF grammar. Supported syntax: `rule = expr;`, quoted terminals
    /// (`"abc"` / `'x'`), `|` alternatives, `()` groups, `?` `*`, `+`, and
    /// `[abc]` character classes. The first rule is the start symbol.
    Ebnf(String),
}

/// Incremental state for guided decoding.
///
/// Create one per generation sequence, call [`GuidedState::mask`] before each
/// sampling step, then feed the decoded token text to [`GuidedState::advance`].
#[derive(Debug, Clone)]
pub struct GuidedState {
    inner: Inner,
}

#[derive(Debug, Clone)]
enum Inner {
    Json { state: JsonMachine },
    Regex { machine: RegexMachine },
    Ebnf { machine: RegexMachine },
}

impl GuidedState {
    /// Build a fresh constraint state, validating the schema/pattern.
    ///
    /// Returns an error for a malformed schema or an unsupported regex feature
    /// instead of silently allowing every token.
    pub fn new(mode: &GuidedMode) -> Result<Self> {
        match mode {
            GuidedMode::Json(text) => {
                let schema = schema_from_str(text)?;
                Ok(Self {
                    inner: Inner::Json {
                        state: JsonMachine::new(Some(schema)),
                    },
                })
            }
            GuidedMode::Regex(pattern) => {
                let ast = RegexParser::new(pattern).parse()?;
                let nfa = build_nfa(&ast)?;
                Ok(Self {
                    inner: Inner::Regex {
                        machine: RegexMachine::new(nfa),
                    },
                })
            }
            GuidedMode::Ebnf(grammar) => {
                let ast = ebnf_to_ast(grammar)?;
                let nfa = build_nfa(&ast)?;
                Ok(Self {
                    inner: Inner::Ebnf {
                        machine: RegexMachine::new(nfa),
                    },
                })
            }
        }
    }

    /// Return one boolean per vocabulary entry: `true` means the token may be
    /// sampled in the current state.
    pub fn mask(&self, vocab: &[String]) -> Vec<bool> {
        match &self.inner {
            Inner::Json { state } => vocab.iter().map(|t| state.can_accept(t)).collect(),
            Inner::Regex { machine } | Inner::Ebnf { machine } => {
                vocab.iter().map(|t| machine.can_accept(t)).collect()
            }
        }
    }

    /// Advance the constraint with the decoded text of the sampled token.
    pub fn advance(&mut self, token: &str) {
        match &mut self.inner {
            Inner::Json { state } => state.advance(token),
            Inner::Regex { machine } | Inner::Ebnf { machine } => machine.advance(token),
        }
    }

    /// Return the longest forced token prefix from the vocabulary at the
    /// current grammar state. When exactly one token is allowed and consuming
    /// it leaves the grammar in a state with another single allowed token, the
    /// whole deterministic span can be emitted without further model passes
    /// (SGLang-style jump-forward). Stops at `max` tokens.
    pub fn forced_tokens(&self, vocab: &[String], max: usize) -> Vec<u32> {
        let mut probe = self.clone();
        let mut out = Vec::new();
        for _ in 0..max {
            let mask = probe.mask(vocab);
            let allowed: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
            if allowed.len() != 1 {
                break;
            }
            let id = allowed[0] as u32;
            out.push(id);
            probe.advance(&vocab[allowed[0]]);
            if probe.is_complete() {
                break;
            }
        }
        out
    }

    /// Whether a complete JSON value / a full regex match has been produced.
    pub fn is_complete(&self) -> bool {
        match &self.inner {
            Inner::Json { state } => state.complete,
            Inner::Regex { machine } | Inner::Ebnf { machine } => machine.accepted,
        }
    }
}

/// Mask `logits` in place: every disallowed entry becomes `-inf`.
///
/// If `mask` is shorter than `logits`, the missing entries are treated as
/// disallowed (fail-safe). Extra mask entries are ignored.
pub fn apply_mask(logits: &mut [f32], mask: &[bool]) {
    // A grammar should always leave at least one legal token. If the mask is
    // empty or fully false (e.g. a schema the tokenizer cannot express, or a
    // state-machine bug), masking everything produces -inf everywhere, NaN
    // after softmax, and a silent fallback to token 0. Fail open instead.
    if !mask.iter().any(|&allowed| allowed) {
        tracing::warn!("guided mask has no allowed token; ignoring it this step");
        return;
    }
    for (i, logit) in logits.iter_mut().enumerate() {
        if mask.get(i) != Some(&true) {
            *logit = f32::NEG_INFINITY;
        }
    }
}

/// Returns `true` when `text` is a syntactically valid JSON document.
pub fn is_json_valid(text: &str) -> bool {
    JsonParser::new(text).parse().is_ok()
}

// ===========================================================================
// A tiny, dependency-free JSON parser
// ===========================================================================

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn parse(mut self) -> Result<JsonValue> {
        self.ws();
        let value = self.value()?;
        self.ws();
        if self.pos != self.bytes.len() {
            bail!("trailing characters in JSON");
        }
        Ok(value)
    }

    fn ws(&mut self) {
        while self
            .bytes
            .get(self.pos)
            .map_or(false, |b| b.is_ascii_whitespace())
        {
            self.pos += 1;
        }
    }

    fn value(&mut self) -> Result<JsonValue> {
        self.ws();
        let c = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| anyhow!("unexpected end of JSON"))?;
        match c {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => Ok(JsonValue::String(self.string()?)),
            b't' => {
                self.literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'n' => {
                self.literal(b"null")?;
                Ok(JsonValue::Null)
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => Err(anyhow!("unexpected character '{}' in JSON", c as char)),
        }
    }

    fn literal(&mut self, expected: &[u8]) -> Result<()> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(anyhow!("invalid JSON literal"))
        }
    }

    fn number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        if !self
            .bytes
            .get(self.pos)
            .map_or(false, |b| b.is_ascii_digit())
        {
            bail!("invalid number in JSON");
        }
        while self
            .bytes
            .get(self.pos)
            .map_or(false, |b| b.is_ascii_digit())
        {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            if !self
                .bytes
                .get(self.pos)
                .map_or(false, |b| b.is_ascii_digit())
            {
                bail!("invalid fraction in JSON number");
            }
            while self
                .bytes
                .get(self.pos)
                .map_or(false, |b| b.is_ascii_digit())
            {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !self
                .bytes
                .get(self.pos)
                .map_or(false, |b| b.is_ascii_digit())
            {
                bail!("invalid exponent in JSON number");
            }
            while self
                .bytes
                .get(self.pos)
                .map_or(false, |b| b.is_ascii_digit())
            {
                self.pos += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])?;
        let n: f64 = text.parse()?;
        Ok(JsonValue::Number(n))
    }

    fn string(&mut self) -> Result<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            bail!("expected JSON string");
        }
        self.pos += 1;
        let mut out: Vec<u8> = Vec::new();
        while let Some(&c) = self.bytes.get(self.pos) {
            self.pos += 1;
            match c {
                b'"' => return Ok(String::from_utf8(out)?),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| anyhow!("unterminated JSON escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                bail!("truncated unicode escape in JSON string");
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])?;
                            let cp = u32::from_str_radix(hex, 16)?;
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| anyhow!("invalid unicode codepoint in JSON"))?;
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            self.pos += 4;
                        }
                        _ => bail!("invalid escape in JSON string"),
                    }
                }
                0..=0x1f => bail!("control character in JSON string"),
                _ => out.push(c),
            }
        }
        bail!("unterminated JSON string")
    }

    fn object(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '{'
        self.ws();
        let mut members: Vec<(String, JsonValue)> = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(members));
        }
        loop {
            self.ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                bail!("expected quoted key in JSON object");
            }
            let key = self.string()?;
            self.ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                bail!("expected ':' in JSON object");
            }
            self.pos += 1;
            let value = self.value()?;
            members.push((key, value));
            self.ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => bail!("expected ',' or '}}' in JSON object"),
            }
        }
        Ok(JsonValue::Object(members))
    }

    fn array(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '['
        self.ws();
        let mut items = Vec::new();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => bail!("expected ',' or ']' in JSON array"),
            }
        }
        Ok(JsonValue::Array(items))
    }
}

fn member<'a>(obj: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// Serialize a parsed value to its canonical, whitespace-free JSON form.
fn canonical_json(value: &JsonValue) -> String {
    match value {
        JsonValue::Null => "null".to_string(),
        JsonValue::Bool(true) => "true".to_string(),
        JsonValue::Bool(false) => "false".to_string(),
        JsonValue::Number(n) => {
            if n.is_finite() && n.fract() == 0.0 && n.abs() < 1.0e15 {
                format!("{}", *n as i64)
            } else {
                format!("{}", n)
            }
        }
        JsonValue::String(s) => format!("\"{}\"", escape_json_string(s)),
        JsonValue::Array(items) => {
            let parts: Vec<String> = items.iter().map(canonical_json).collect();
            format!("[{}]", parts.join(","))
        }
        JsonValue::Object(members) => {
            let parts: Vec<String> = members
                .iter()
                .map(|(k, v)| format!("\"{}\":{}", escape_json_string(k), canonical_json(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn escape_json_string(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push(c),
        }
    }
    out
}

// ===========================================================================
// Schema representation and parsing
// ===========================================================================

const K_OBJECT: u8 = 1 << 0;
const K_ARRAY: u8 = 1 << 1;
const K_STRING: u8 = 1 << 2;
const K_NUMBER: u8 = 1 << 3;
const K_BOOL: u8 = 1 << 4;
const K_NULL: u8 = 1 << 5;
const K_ANY: u8 = (1 << 6) - 1;

#[derive(Debug, Clone)]
struct Schema {
    kind: SchemaKind,
    /// Canonical JSON text of every allowed value, when `enum` is present.
    enum_values: Vec<String>,
}

#[derive(Debug, Clone)]
enum SchemaKind {
    Object {
        properties: Vec<(String, Schema)>,
        required: Vec<String>,
    },
    Array {
        item: Option<Box<Schema>>,
    },
    String,
    Number,
    Integer,
    Boolean,
    Null,
    Any,
}

impl Schema {
    fn allowed_kinds(&self) -> u8 {
        match self.kind {
            SchemaKind::Object { .. } => K_OBJECT,
            SchemaKind::Array { .. } => K_ARRAY,
            SchemaKind::String => K_STRING,
            SchemaKind::Number => K_NUMBER,
            SchemaKind::Integer => K_NUMBER,
            SchemaKind::Boolean => K_BOOL,
            SchemaKind::Null => K_NULL,
            SchemaKind::Any => K_ANY,
        }
    }

    fn is_integer_only(&self) -> bool {
        matches!(self.kind, SchemaKind::Integer)
    }

    fn object_keys(&self) -> Option<Vec<String>> {
        match &self.kind {
            SchemaKind::Object { properties, .. } if !properties.is_empty() => {
                Some(properties.iter().map(|(k, _)| k.clone()).collect())
            }
            _ => None,
        }
    }

    fn object_prop(&self, key: &str) -> Option<&Schema> {
        match &self.kind {
            SchemaKind::Object { properties, .. } => {
                properties.iter().find(|(k, _)| k == key).map(|(_, s)| s)
            }
            _ => None,
        }
    }

    fn object_required(&self) -> &[String] {
        match &self.kind {
            SchemaKind::Object { required, .. } => required,
            _ => &[],
        }
    }

    fn array_item(&self) -> Option<&Schema> {
        match &self.kind {
            SchemaKind::Array { item } => item.as_deref(),
            _ => None,
        }
    }
}

fn schema_from_str(text: &str) -> Result<Schema> {
    let value = JsonParser::new(text).parse()?;
    schema_from_value(&value)
}

fn schema_from_value(value: &JsonValue) -> Result<Schema> {
    let obj = match value {
        JsonValue::Object(o) => o,
        _ => bail!("JSON schema must be an object"),
    };

    let enum_values = match member(obj, "enum") {
        None => Vec::new(),
        Some(JsonValue::Array(items)) => items.iter().map(canonical_json).collect(),
        Some(_) => bail!("schema 'enum' must be an array"),
    };

    let kind = match member(obj, "type") {
        None => SchemaKind::Any,
        Some(JsonValue::String(t)) => match t.as_str() {
            "object" => {
                let properties = match member(obj, "properties") {
                    None => Vec::new(),
                    Some(JsonValue::Object(props)) => {
                        let mut out = Vec::new();
                        for (name, def) in props {
                            out.push((name.clone(), schema_from_value(def)?));
                        }
                        out
                    }
                    Some(_) => bail!("schema 'properties' must be an object"),
                };
                let required = match member(obj, "required") {
                    None => Vec::new(),
                    Some(JsonValue::Array(items)) => items
                        .iter()
                        .map(|v| match v {
                            JsonValue::String(s) => Ok(s.clone()),
                            _ => Err(anyhow!("schema 'required' must contain strings")),
                        })
                        .collect::<Result<Vec<_>>>()?,
                    Some(_) => bail!("schema 'required' must be an array"),
                };
                SchemaKind::Object {
                    properties,
                    required,
                }
            }
            "array" => {
                let item = match member(obj, "items") {
                    None => None,
                    Some(v) => Some(Box::new(schema_from_value(v)?)),
                };
                SchemaKind::Array { item }
            }
            "string" => SchemaKind::String,
            "number" => SchemaKind::Number,
            "integer" => SchemaKind::Integer,
            "boolean" => SchemaKind::Boolean,
            "null" => SchemaKind::Null,
            other => bail!("unsupported schema type: {}", other),
        },
        Some(_) => bail!("schema 'type' must be a string"),
    };

    Ok(Schema { kind, enum_values })
}

// ===========================================================================
// JSON generation state machine
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameKind {
    Object,
    Array,
}

#[derive(Debug, Clone)]
struct Frame {
    kind: FrameKind,
    /// Schema of this container (used for its keys / items).
    schema: Option<Schema>,
    count: usize,
    last_key: Option<String>,
    seen_keys: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    Value,
    ObjKeyOrEnd,
    ObjKey,
    Colon,
    CommaOrEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrKind {
    Key,
    Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Keyword {
    True,
    False,
    Null,
}

impl Keyword {
    fn text(self) -> &'static str {
        match self {
            Keyword::True => "true",
            Keyword::False => "false",
            Keyword::Null => "null",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumState {
    Sign,
    Int,
    Dot,
    Frac,
    ExpMark,
    ExpSign,
    Exp,
}

#[derive(Debug, Clone)]
struct JsonMachine {
    root_schema: Option<Schema>,
    frames: Vec<Frame>,
    expect: Expect,
    /// Schema for the value currently expected / being consumed.
    schema: Option<Schema>,
    kw: Option<(Keyword, usize)>,
    num: Option<NumState>,
    str_kind: Option<StrKind>,
    str_buf: String,
    str_escape: bool,
    enum_left: Vec<String>,
    enum_pos: Vec<usize>,
    enum_active: bool,
    complete: bool,
}

impl JsonMachine {
    fn new(root_schema: Option<Schema>) -> Self {
        Self {
            schema: root_schema.clone(),
            root_schema,
            frames: Vec::new(),
            expect: Expect::Value,
            kw: None,
            num: None,
            str_kind: None,
            str_buf: String::new(),
            str_escape: false,
            enum_left: Vec::new(),
            enum_pos: Vec::new(),
            enum_active: false,
            complete: false,
        }
    }

    fn advance(&mut self, token: &str) {
        for ch in token.chars() {
            if !self.step(ch) {
                break;
            }
        }
    }

    fn can_accept(&self, token: &str) -> bool {
        // JSON never requires whitespace: `{"a":1}` is valid without it.
        // Pure-whitespace tokens are legal in the grammar but let a small model
        // burn its whole token budget emitting spaces before the first value.
        if token.chars().all(|c| c.is_whitespace()) {
            return false;
        }
        let mut probe = self.clone();
        for ch in token.chars() {
            if !probe.step(ch) {
                return false;
            }
        }
        true
    }

    /// Consume one character. Returns `false` when the character cannot appear
    /// here; the caller (mask/advance) treats that as a rejected token.
    fn step(&mut self, ch: char) -> bool {
        loop {
            if self.complete {
                return ch.is_whitespace();
            }
            if self.enum_active {
                return self.step_enum(ch);
            }
            if let Some((kw, pos)) = self.kw {
                let text = kw.text();
                if pos < text.len() && text.as_bytes()[pos] == ch as u8 {
                    if pos + 1 == text.len() {
                        self.kw = None;
                        self.finish_value();
                    } else {
                        self.kw = Some((kw, pos + 1));
                    }
                    return true;
                }
                return false;
            }
            if self.num.is_some() {
                if self.number_continue(ch) {
                    return true;
                }
                // A delimiter ends the number: finalize, then reprocess `ch`.
                self.num = None;
                self.finish_value();
                continue;
            }
            if self.str_kind.is_some() {
                return self.step_string(ch);
            }
            if ch.is_whitespace() {
                return true;
            }
            return match self.expect {
                Expect::Value => self.start_value(ch),
                Expect::ObjKeyOrEnd => self.start_key(true, ch),
                Expect::ObjKey => self.start_key(false, ch),
                Expect::Colon => {
                    if ch == ':' {
                        self.enter_value();
                        true
                    } else {
                        false
                    }
                }
                Expect::CommaOrEnd => self.comma_or_end(ch),
            };
        }
    }

    /// The schema expected for the next value, derived from the current frame.
    fn value_schema(&self) -> Option<Schema> {
        if self.frames.is_empty() {
            return self.root_schema.clone();
        }
        let top = self.frames.last().unwrap();
        match top.kind {
            FrameKind::Array => top.schema.as_ref().and_then(|s| s.array_item()).cloned(),
            FrameKind::Object => top
                .last_key
                .as_ref()
                .and_then(|k| top.schema.as_ref().and_then(|s| s.object_prop(k)))
                .cloned(),
        }
    }

    fn enter_value(&mut self) {
        self.schema = self.value_schema();
        self.expect = Expect::Value;
    }

    fn finish_value(&mut self) {
        self.num = None;
        self.kw = None;
        self.enum_active = false;
        if let Some(top) = self.frames.last_mut() {
            top.count += 1;
        }
        self.expect = Expect::CommaOrEnd;
        if self.frames.is_empty() {
            self.complete = true;
        }
    }

    fn can_close_object(&self) -> bool {
        let top = match self.frames.last() {
            Some(f) if f.kind == FrameKind::Object => f,
            _ => return false,
        };
        let required = top
            .schema
            .as_ref()
            .map(|s| s.object_required().to_vec())
            .unwrap_or_default();
        required.iter().all(|r| top.seen_keys.contains(r))
    }

    fn start_value(&mut self, ch: char) -> bool {
        // An empty array closes without a value (checked before enum handling).
        if ch == ']' {
            if let Some(top) = self.frames.last() {
                if top.kind == FrameKind::Array && top.count == 0 {
                    self.frames.pop();
                    self.finish_value();
                    return true;
                }
            }
            return false;
        }

        // Enum matching supersedes generic type checks.
        if let Some(schema) = self.schema.clone() {
            if !schema.enum_values.is_empty() {
                self.enum_left = schema.enum_values;
                self.enum_pos = vec![0; self.enum_left.len()];
                self.enum_active = true;
                return self.step_enum(ch);
            }
        }

        let kinds = self
            .schema
            .as_ref()
            .map(|s| s.allowed_kinds())
            .unwrap_or(K_ANY);

        if ch == '"' && kinds & K_STRING != 0 {
            self.str_kind = Some(StrKind::Value);
            self.str_buf.clear();
            self.str_escape = false;
            return true;
        }
        if ch == '{' && kinds & K_OBJECT != 0 {
            let schema = self.schema.clone();
            self.frames.push(Frame {
                kind: FrameKind::Object,
                schema,
                count: 0,
                last_key: None,
                seen_keys: Vec::new(),
            });
            self.expect = Expect::ObjKeyOrEnd;
            self.schema = None;
            return true;
        }
        if ch == '[' && kinds & K_ARRAY != 0 {
            let schema = self.schema.clone();
            self.frames.push(Frame {
                kind: FrameKind::Array,
                schema,
                count: 0,
                last_key: None,
                seen_keys: Vec::new(),
            });
            self.enter_value();
            return true;
        }
        if matches!(ch, 't' | 'f' | 'n') && kinds & (K_BOOL | K_NULL) != 0 {
            let kw = match ch {
                't' => Keyword::True,
                'f' => Keyword::False,
                _ => Keyword::Null,
            };
            let ok = match kw {
                Keyword::True | Keyword::False => kinds & K_BOOL != 0,
                Keyword::Null => kinds & K_NULL != 0,
            };
            if ok {
                self.kw = Some((kw, 1));
                return true;
            }
            return false;
        }
        if (ch == '-' || ch.is_ascii_digit()) && kinds & K_NUMBER != 0 {
            self.num = Some(if ch == '-' {
                NumState::Sign
            } else {
                NumState::Int
            });
            return true;
        }
        false
    }

    fn number_continue(&mut self, ch: char) -> bool {
        let int_only = self.schema.as_ref().map_or(false, |s| s.is_integer_only());
        let state = self.num.as_mut().unwrap();
        let next = match *state {
            NumState::Sign => {
                if ch.is_ascii_digit() {
                    NumState::Int
                } else {
                    return false;
                }
            }
            NumState::Int => {
                if ch.is_ascii_digit() {
                    NumState::Int
                } else if ch == '.' && !int_only {
                    NumState::Dot
                } else if matches!(ch, 'e' | 'E') && !int_only {
                    NumState::ExpMark
                } else {
                    return false;
                }
            }
            NumState::Dot => {
                if ch.is_ascii_digit() {
                    NumState::Frac
                } else {
                    return false;
                }
            }
            NumState::Frac => {
                if ch.is_ascii_digit() {
                    NumState::Frac
                } else if matches!(ch, 'e' | 'E') {
                    NumState::ExpMark
                } else {
                    return false;
                }
            }
            NumState::ExpMark => {
                if matches!(ch, '+' | '-') {
                    NumState::ExpSign
                } else if ch.is_ascii_digit() {
                    NumState::Exp
                } else {
                    return false;
                }
            }
            NumState::ExpSign => {
                if ch.is_ascii_digit() {
                    NumState::Exp
                } else {
                    return false;
                }
            }
            NumState::Exp => {
                if ch.is_ascii_digit() {
                    NumState::Exp
                } else {
                    return false;
                }
            }
        };
        *state = next;
        true
    }

    fn step_string(&mut self, ch: char) -> bool {
        if self.str_escape {
            self.str_buf.push(ch);
            self.str_escape = false;
            return true;
        }
        if ch == '\\' {
            self.str_escape = true;
            return true;
        }
        if ch == '"' {
            let text = std::mem::take(&mut self.str_buf);
            let kind = self.str_kind.take().unwrap();
            if kind == StrKind::Key {
                let top = self.frames.last_mut().unwrap();
                if let Some(keys) = top.schema.as_ref().and_then(|s| s.object_keys()) {
                    if !keys.iter().any(|k| k == &text) {
                        return false;
                    }
                }
                top.last_key = Some(text.clone());
                top.seen_keys.push(text);
                self.expect = Expect::Colon;
            } else {
                self.finish_value();
            }
            return true;
        }
        if matches!(ch, '\n' | '\r' | '\t') {
            return false;
        }
        self.str_buf.push(ch);
        // For object keys, keep only prefixes of a declared property name so
        // the mask can reject impossible keys a character at a time.
        if self.str_kind == Some(StrKind::Key) {
            if let Some(keys) = self
                .frames
                .last()
                .and_then(|f| f.schema.as_ref())
                .and_then(|s| s.object_keys())
            {
                if !keys.iter().any(|k| k.starts_with(&self.str_buf)) {
                    return false;
                }
            }
        }
        true
    }

    fn start_key(&mut self, allow_end: bool, ch: char) -> bool {
        if self.frames.last().map(|f| f.kind) != Some(FrameKind::Object) {
            return false;
        }
        if ch == '"' {
            self.str_kind = Some(StrKind::Key);
            self.str_buf.clear();
            self.str_escape = false;
            return true;
        }
        if allow_end && ch == '}' && self.can_close_object() {
            self.frames.pop();
            self.finish_value();
            return true;
        }
        false
    }

    fn comma_or_end(&mut self, ch: char) -> bool {
        let kind = match self.frames.last() {
            Some(f) => f.kind,
            None => return ch.is_whitespace(),
        };
        if kind == FrameKind::Object {
            if ch == ',' {
                self.expect = Expect::ObjKey;
                true
            } else if ch == '}' && self.can_close_object() {
                self.frames.pop();
                self.finish_value();
                true
            } else {
                false
            }
        } else if ch == ',' {
            self.enter_value();
            true
        } else if ch == ']' {
            self.frames.pop();
            self.finish_value();
            true
        } else {
            false
        }
    }

    fn step_enum(&mut self, ch: char) -> bool {
        let mut viable = false;
        let mut completed = false;
        let mut next_left: Vec<String> = Vec::with_capacity(self.enum_left.len());
        let mut next_pos: Vec<usize> = Vec::with_capacity(self.enum_pos.len());
        for i in 0..self.enum_left.len() {
            let next = {
                let target = self.enum_left[i].as_bytes();
                let pos = self.enum_pos[i];
                if pos < target.len() && target[pos] == ch as u8 {
                    Some((pos + 1, target.len()))
                } else {
                    None
                }
            };
            if let Some((next, full_len)) = next {
                viable = true;
                if next == full_len {
                    completed = true;
                }
                next_left.push(std::mem::take(&mut self.enum_left[i]));
                next_pos.push(next);
            }
        }
        if !viable {
            self.enum_active = false;
            return false;
        }
        self.enum_left = next_left;
        self.enum_pos = next_pos;
        // Finalize on the first fully matched enum value. Enumerations with
        // one value being a strict prefix of another are rare; this keeps the
        // automaton small and deterministic.
        if completed {
            self.enum_active = false;
            self.finish_value();
        }
        true
    }
}

// ===========================================================================
// Regex parser + Thompson NFA
// ===========================================================================

#[derive(Debug, Clone)]
enum Ast {
    Empty,
    Literal(char),
    Any,
    Class(CharClass),
    Start,
    End,
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat(Box<Ast>, usize, Option<usize>),
}

#[derive(Debug, Clone)]
struct CharClass {
    negated: bool,
    items: Vec<ClassItem>,
}

#[derive(Debug, Clone)]
enum ClassItem {
    Char(char),
    Range(char, char),
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
}

impl CharClass {
    fn matches(&self, c: char) -> bool {
        let mut matched = false;
        for item in &self.items {
            let hit = match item {
                ClassItem::Char(x) => c == *x,
                ClassItem::Range(a, b) => *a <= c && c <= *b,
                ClassItem::Digit => c.is_ascii_digit(),
                ClassItem::NotDigit => !c.is_ascii_digit(),
                ClassItem::Word => c.is_ascii_alphanumeric() || c == '_',
                ClassItem::NotWord => !(c.is_ascii_alphanumeric() || c == '_'),
                ClassItem::Space => c.is_whitespace(),
                ClassItem::NotSpace => !c.is_whitespace(),
            };
            if hit {
                matched = true;
                break;
            }
        }
        matched != self.negated
    }
}

#[derive(Debug, Clone)]
enum CharMatcher {
    Any,
    Literal(char),
    Class(CharClass),
}

impl CharMatcher {
    fn matches(&self, c: char) -> bool {
        match self {
            CharMatcher::Any => c != '\n',
            CharMatcher::Literal(x) => c == *x,
            CharMatcher::Class(cc) => cc.matches(c),
        }
    }
}

/// Translate a small EBNF grammar into the regex AST so it can reuse the NFA
/// engine. Supports: `rule = expr;`, quoted terminals, `|`, `()`, `? * +`,
/// and `[abc]` character classes. `{}` is treated as `*`.
fn ebnf_to_ast(grammar: &str) -> Result<Ast> {
    // Parse rules into a name -> raw expression string map.
    let mut rules: HashMap<String, String> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let chars: Vec<char> = grammar.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        // Skip whitespace.
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        // Rule name: [A-Za-z_][A-Za-z0-9_]*
        let start = i;
        if i >= chars.len() || !(chars[i].is_ascii_alphabetic() || chars[i] == '_') {
            bail!("EBNF: expected rule name at offset {start}");
        }
        i += 1;
        while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
            i += 1;
        }
        let name: String = chars[start..i].iter().collect();
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() || chars[i] != '=' {
            bail!("EBNF: expected '=' after rule '{name}'");
        }
        i += 1;
        // Expression runs until an unquoted ';'.
        let expr_start = i;
        let mut quote: Option<char> = None;
        while i < chars.len() {
            let c = chars[i];
            if let Some(q) = quote {
                if c == q {
                    quote = None;
                }
            } else if c == '"' || c == '\'' {
                quote = Some(c);
            } else if c == ';' {
                break;
            }
            i += 1;
        }
        if i >= chars.len() {
            bail!("EBNF: missing ';' after rule '{name}'");
        }
        let expr: String = chars[expr_start..i].iter().collect();
        if !rules.contains_key(&name) {
            order.push(name.clone());
        }
        rules.insert(name, expr);
        i += 1;
    }
    let start_rule = order
        .first()
        .ok_or_else(|| anyhow!("EBNF: no rules"))?
        .clone();
    let mut builder = EbnfBuilder {
        rules: &rules,
        expanding: Vec::new(),
    };
    builder.expand(&start_rule)
}

struct EbnfBuilder<'a> {
    rules: &'a HashMap<String, String>,
    expanding: Vec<String>,
}

impl<'a> EbnfBuilder<'a> {
    fn expand(&mut self, name: &str) -> Result<Ast> {
        if self.expanding.iter().any(|n| n == name) {
            bail!("EBNF: left recursion in rule '{name}'");
        }
        let expr = self
            .rules
            .get(name)
            .ok_or_else(|| anyhow!("EBNF: undefined rule '{name}'"))?
            .clone();
        self.expanding.push(name.to_string());
        let ast = self.parse_expr(&expr)?;
        self.expanding.pop();
        Ok(ast)
    }

    fn parse_expr(&mut self, expr: &str) -> Result<Ast> {
        let chars: Vec<char> = expr.chars().collect();
        let mut parser = EbnfExpr {
            chars,
            pos: 0,
            rules: self,
        };
        parser.parse_alt()
    }
}

struct EbnfExpr<'a, 'b> {
    chars: Vec<char>,
    pos: usize,
    rules: &'a mut EbnfBuilder<'b>,
}

impl EbnfExpr<'_, '_> {
    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_alt(&mut self) -> Result<Ast> {
        let mut branches = vec![self.parse_seq()?];
        loop {
            self.skip_ws();
            if self.pos >= self.chars.len() || self.chars[self.pos] != '|' {
                break;
            }
            self.pos += 1;
            branches.push(self.parse_seq()?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Ast::Alt(branches)
        })
    }

    fn parse_seq(&mut self) -> Result<Ast> {
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.pos >= self.chars.len()
                || self.chars[self.pos] == '|'
                || self.chars[self.pos] == ')'
            {
                break;
            }
            items.push(self.parse_repeat()?);
        }
        Ok(if items.is_empty() {
            Ast::Empty
        } else if items.len() == 1 {
            items.pop().unwrap()
        } else {
            Ast::Concat(items)
        })
    }

    fn parse_repeat(&mut self) -> Result<Ast> {
        let atom = self.parse_atom()?;
        self.skip_ws();
        let (min, max) = if self.pos < self.chars.len() {
            match self.chars[self.pos] {
                '?' => (0, Some(1)),
                '*' => (0, None),
                '+' => (1, None),
                '{' => {
                    // Treat `{...}` as unbounded repetition; contents ignored.
                    let mut depth = 1;
                    self.pos += 1;
                    while self.pos < self.chars.len() && depth > 0 {
                        if self.chars[self.pos] == '{' {
                            depth += 1;
                        }
                        if self.chars[self.pos] == '}' {
                            depth -= 1;
                        }
                        self.pos += 1;
                    }
                    (0, None)
                }
                _ => (1, Some(1)),
            }
        } else {
            (1, Some(1))
        };
        if min != 1 || max != Some(1) {
            self.pos += 1;
        }
        Ok(Ast::Repeat(Box::new(atom), min, max))
    }

    fn parse_atom(&mut self) -> Result<Ast> {
        self.skip_ws();
        if self.pos >= self.chars.len() {
            bail!("EBNF: unexpected end of expression");
        }
        let c = self.chars[self.pos];
        if c == '(' {
            self.pos += 1;
            let inner = self.parse_alt()?;
            self.skip_ws();
            if self.pos >= self.chars.len() || self.chars[self.pos] != ')' {
                bail!("EBNF: expected ')'");
            }
            self.pos += 1;
            return Ok(inner);
        }
        if c == '"' || c == '\'' {
            let quote = c;
            self.pos += 1;
            let mut s = String::new();
            while self.pos < self.chars.len() && self.chars[self.pos] != quote {
                s.push(self.chars[self.pos]);
                self.pos += 1;
            }
            if self.pos >= self.chars.len() {
                bail!("EBNF: unterminated terminal");
            }
            self.pos += 1;
            let parts: Vec<Ast> = s.chars().map(Ast::Literal).collect();
            return Ok(if parts.is_empty() {
                Ast::Empty
            } else if parts.len() == 1 {
                parts[0].clone()
            } else {
                Ast::Concat(parts)
            });
        }
        if c == '[' {
            self.pos += 1;
            let mut items = Vec::new();
            while self.pos < self.chars.len() && self.chars[self.pos] != ']' {
                items.push(ClassItem::Char(self.chars[self.pos]));
                self.pos += 1;
            }
            if self.pos >= self.chars.len() {
                bail!("EBNF: unterminated character class");
            }
            self.pos += 1;
            return Ok(Ast::Class(CharClass {
                negated: false,
                items,
            }));
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = self.pos;
            while self.pos < self.chars.len()
                && (self.chars[self.pos].is_ascii_alphanumeric() || self.chars[self.pos] == '_')
            {
                self.pos += 1;
            }
            let name: String = self.chars[start..self.pos].iter().collect();
            return self.rules.expand(&name);
        }
        bail!("EBNF: unexpected character '{c}'");
    }
}

struct RegexParser {
    chars: Vec<char>,
    pos: usize,
}

impl RegexParser {
    fn new(pattern: &str) -> Self {
        Self {
            chars: pattern.chars().collect(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn parse(mut self) -> Result<Ast> {
        if self.chars.is_empty() {
            return Ok(Ast::Empty);
        }
        let ast = self.parse_alt()?;
        if self.pos != self.chars.len() {
            bail!(
                "unsupported or malformed regex near '{}'",
                self.chars[self.pos]
            );
        }
        Ok(ast)
    }

    fn parse_alt(&mut self) -> Result<Ast> {
        let mut alts = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.next();
            alts.push(self.parse_concat()?);
        }
        if alts.len() == 1 {
            Ok(alts.pop().unwrap())
        } else {
            Ok(Ast::Alt(alts))
        }
    }

    fn parse_concat(&mut self) -> Result<Ast> {
        let mut parts = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            parts.push(self.parse_repeat()?);
        }
        if parts.is_empty() {
            Ok(Ast::Empty)
        } else if parts.len() == 1 {
            Ok(parts.pop().unwrap())
        } else {
            Ok(Ast::Concat(parts))
        }
    }

    fn parse_repeat(&mut self) -> Result<Ast> {
        let atom = self.parse_atom()?;
        let quant = match self.peek() {
            Some('*') => {
                self.next();
                Some((0, None))
            }
            Some('+') => {
                self.next();
                Some((1, None))
            }
            Some('?') => {
                self.next();
                Some((0, Some(1)))
            }
            Some('{') => {
                self.next();
                let min = self.parse_uint()?;
                let max = if self.peek() == Some(',') {
                    self.next();
                    if self.peek() == Some('}') {
                        None
                    } else {
                        Some(self.parse_uint()?)
                    }
                } else {
                    Some(min)
                };
                if self.next() != Some('}') {
                    bail!("unterminated regex quantifier");
                }
                if let Some(m) = max {
                    if m < min {
                        bail!("regex quantifier has max < min");
                    }
                }
                Some((min, max))
            }
            _ => None,
        };
        if quant.is_none() {
            return Ok(atom);
        }
        // Lazy/possessive quantifiers are outside the supported subset.
        if matches!(self.peek(), Some('?') | Some('+')) {
            bail!("lazy/possessive regex quantifiers are unsupported");
        }
        let (min, max) = quant.unwrap();
        Ok(Ast::Repeat(Box::new(atom), min, max))
    }

    fn parse_uint(&mut self) -> Result<usize> {
        let start = self.pos;
        while self.peek().map_or(false, |c| c.is_ascii_digit()) {
            self.next();
        }
        if self.pos == start {
            bail!("expected integer in regex quantifier");
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        let value: usize = text.parse()?;
        if value > 10_000 {
            bail!("regex quantifier too large");
        }
        Ok(value)
    }

    fn parse_atom(&mut self) -> Result<Ast> {
        let c = self
            .next()
            .ok_or_else(|| anyhow!("unexpected end of regex"))?;
        match c {
            '(' => {
                if self.peek() == Some('?') {
                    // Only the non-capturing group `(?:...)` is supported.
                    if self.chars.get(self.pos + 1) == Some(&':') {
                        self.pos += 2;
                    } else {
                        bail!("lookaround / special groups are unsupported in regex");
                    }
                }
                let inner = self.parse_alt()?;
                if self.next() != Some(')') {
                    bail!("unclosed regex group");
                }
                Ok(inner)
            }
            '[' => self.parse_class(),
            '.' => Ok(Ast::Any),
            '^' => Ok(Ast::Start),
            '$' => Ok(Ast::End),
            '\\' => self.parse_escape(),
            '*' | '+' | '?' => bail!("regex quantifier has no preceding atom"),
            ')' | ']' | '{' | '}' => bail!("unmatched '{}' in regex", c),
            _ => Ok(Ast::Literal(c)),
        }
    }

    fn parse_escape(&mut self) -> Result<Ast> {
        let c = self
            .next()
            .ok_or_else(|| anyhow!("trailing backslash in regex"))?;
        let class = match c {
            'd' => Some(ClassItem::Digit),
            'D' => Some(ClassItem::NotDigit),
            'w' => Some(ClassItem::Word),
            'W' => Some(ClassItem::NotWord),
            's' => Some(ClassItem::Space),
            'S' => Some(ClassItem::NotSpace),
            _ => None,
        };
        if let Some(item) = class {
            return Ok(Ast::Class(CharClass {
                negated: false,
                items: vec![item],
            }));
        }
        let literal = match c {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            '0' => '\0',
            '1'..='9' => bail!("regex backreferences are unsupported"),
            c if "\\.^$|()[]{}*+?-".contains(c) => c,
            _ => bail!("unsupported regex escape '\\{}'", c),
        };
        Ok(Ast::Literal(literal))
    }

    fn parse_class(&mut self) -> Result<Ast> {
        let negated = if self.peek() == Some('^') {
            self.next();
            true
        } else {
            false
        };
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == ']' {
                break;
            }
            let first = self.parse_class_char()?;
            if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                self.next(); // '-'
                let second = self.parse_class_char()?;
                match (first, second) {
                    (ClassItem::Char(a), ClassItem::Char(b)) => {
                        if a > b {
                            bail!("invalid regex character range");
                        }
                        items.push(ClassItem::Range(a, b));
                    }
                    _ => bail!("invalid regex character range operand"),
                }
            } else {
                items.push(first);
            }
        }
        if self.next() != Some(']') {
            bail!("unclosed regex character class");
        }
        Ok(Ast::Class(CharClass { negated, items }))
    }

    fn parse_class_char(&mut self) -> Result<ClassItem> {
        let c = self.next().ok_or_else(|| anyhow!("unclosed regex class"))?;
        if c != '\\' {
            return Ok(ClassItem::Char(c));
        }
        let e = self
            .next()
            .ok_or_else(|| anyhow!("trailing backslash in class"))?;
        Ok(match e {
            'd' => ClassItem::Digit,
            'D' => ClassItem::NotDigit,
            'w' => ClassItem::Word,
            'W' => ClassItem::NotWord,
            's' => ClassItem::Space,
            'S' => ClassItem::NotSpace,
            'n' => ClassItem::Char('\n'),
            'r' => ClassItem::Char('\r'),
            't' => ClassItem::Char('\t'),
            c if "\\.^$|()[]{}*+?-".contains(c) => ClassItem::Char(c),
            _ => bail!("unsupported regex class escape '\\{}'", e),
        })
    }
}

#[derive(Debug, Clone)]
enum NState {
    Eps(Vec<usize>),
    Char(CharMatcher, usize),
    AssertStart(usize),
    AssertEnd(usize),
    Accept,
}

#[derive(Debug, Clone)]
struct Nfa {
    states: Vec<NState>,
    start: usize,
    accept: usize,
}

#[derive(Debug, Clone)]
struct Frag {
    start: usize,
    outs: Vec<usize>,
}

const MAX_NFA_STATES: usize = 20_000;

fn new_state(states: &mut Vec<NState>, state: NState) -> Result<usize> {
    if states.len() >= MAX_NFA_STATES {
        bail!("regex expands to too many NFA states");
    }
    states.push(state);
    Ok(states.len() - 1)
}

fn add_eps(states: &mut [NState], from: usize, to: usize) {
    if let NState::Eps(v) = &mut states[from] {
        v.push(to);
    }
}

fn patch(outs: &[usize], target: usize, states: &mut [NState]) {
    for &idx in outs {
        add_eps(states, idx, target);
    }
}

fn concat_all(mut frags: Vec<Frag>, _states: &mut Vec<NState>) -> Frag {
    let mut result = frags.remove(0);
    for frag in frags {
        patch(&result.outs, frag.start, _states);
        result.outs = frag.outs;
    }
    result
}

fn optional(frag: Frag, states: &mut Vec<NState>) -> Result<Frag> {
    let s = new_state(states, NState::Eps(Vec::new()))?;
    let e = new_state(states, NState::Eps(Vec::new()))?;
    add_eps(states, s, frag.start);
    add_eps(states, s, e);
    patch(&frag.outs, e, states);
    Ok(Frag {
        start: s,
        outs: vec![e],
    })
}

fn star(frag: Frag, states: &mut Vec<NState>) -> Result<Frag> {
    let s = new_state(states, NState::Eps(Vec::new()))?;
    let e = new_state(states, NState::Eps(Vec::new()))?;
    add_eps(states, s, frag.start);
    add_eps(states, s, e);
    patch(&frag.outs, s, states);
    Ok(Frag {
        start: s,
        outs: vec![e],
    })
}

fn build(ast: &Ast, states: &mut Vec<NState>) -> Result<Frag> {
    match ast {
        Ast::Empty => {
            let s = new_state(states, NState::Eps(Vec::new()))?;
            Ok(Frag {
                start: s,
                outs: vec![s],
            })
        }
        Ast::Literal(c) => build_char(CharMatcher::Literal(*c), states),
        Ast::Any => build_char(CharMatcher::Any, states),
        Ast::Class(cc) => build_char(CharMatcher::Class(cc.clone()), states),
        Ast::Start => {
            let e = new_state(states, NState::Eps(Vec::new()))?;
            let s = new_state(states, NState::AssertStart(e))?;
            Ok(Frag {
                start: s,
                outs: vec![e],
            })
        }
        Ast::End => {
            let e = new_state(states, NState::Eps(Vec::new()))?;
            let s = new_state(states, NState::AssertEnd(e))?;
            Ok(Frag {
                start: s,
                outs: vec![e],
            })
        }
        Ast::Concat(parts) => {
            let mut frags = Vec::with_capacity(parts.len());
            for p in parts {
                frags.push(build(p, states)?);
            }
            Ok(concat_all(frags, states))
        }
        Ast::Alt(alts) => {
            let mut frags = Vec::with_capacity(alts.len());
            for a in alts {
                frags.push(build(a, states)?);
            }
            let s = new_state(states, NState::Eps(Vec::new()))?;
            let mut outs = Vec::new();
            for frag in &frags {
                add_eps(states, s, frag.start);
                outs.extend(frag.outs.iter().copied());
            }
            Ok(Frag { start: s, outs })
        }
        Ast::Repeat(inner, min, max) => {
            let mut parts = Vec::new();
            for _ in 0..*min {
                parts.push(build(inner, states)?);
            }
            match max {
                Some(m) => {
                    for _ in *min..*m {
                        parts.push(optional(build(inner, states)?, states)?);
                    }
                }
                None => parts.push(star(build(inner, states)?, states)?),
            }
            if parts.is_empty() {
                let s = new_state(states, NState::Eps(Vec::new()))?;
                Ok(Frag {
                    start: s,
                    outs: vec![s],
                })
            } else {
                Ok(concat_all(parts, states))
            }
        }
    }
}

fn build_char(matcher: CharMatcher, states: &mut Vec<NState>) -> Result<Frag> {
    let e = new_state(states, NState::Eps(Vec::new()))?;
    let s = new_state(states, NState::Char(matcher, e))?;
    Ok(Frag {
        start: s,
        outs: vec![e],
    })
}

fn build_nfa(ast: &Ast) -> Result<Nfa> {
    let mut states = Vec::new();
    let frag = build(ast, &mut states)?;
    let accept = new_state(&mut states, NState::Accept)?;
    patch(&frag.outs, accept, &mut states);
    Ok(Nfa {
        states,
        start: frag.start,
        accept,
    })
}

fn closure(nfa: &Nfa, seeds: &[bool], pos: usize) -> Vec<bool> {
    let n = nfa.states.len();
    let mut active = vec![false; n];
    let mut stack = Vec::new();
    for i in 0..n {
        if seeds[i] {
            active[i] = true;
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        match &nfa.states[i] {
            NState::Eps(targets) => {
                for &t in targets {
                    if !active[t] {
                        active[t] = true;
                        stack.push(t);
                    }
                }
            }
            NState::AssertStart(t) => {
                if pos == 0 && !active[*t] {
                    active[*t] = true;
                    stack.push(*t);
                }
            }
            NState::AssertEnd(t) => {
                // Soft end anchor: always crossable.
                if !active[*t] {
                    active[*t] = true;
                    stack.push(*t);
                }
            }
            _ => {}
        }
    }
    active
}

#[derive(Debug, Clone)]
struct RegexMachine {
    nfa: Nfa,
    pos: usize,
    active: Vec<bool>,
    accepted: bool,
}

impl RegexMachine {
    fn new(nfa: Nfa) -> Self {
        let mut seeds = vec![false; nfa.states.len()];
        seeds[nfa.start] = true;
        let active = closure(&nfa, &seeds, 0);
        let accepted = active[nfa.accept];
        Self {
            nfa,
            pos: 0,
            active,
            accepted,
        }
    }

    fn advance(&mut self, token: &str) {
        for ch in token.chars() {
            if !self.step(ch) {
                break;
            }
        }
    }

    fn can_accept(&self, token: &str) -> bool {
        let mut probe = self.clone();
        for ch in token.chars() {
            if !probe.step(ch) {
                return false;
            }
        }
        true
    }

    fn step(&mut self, ch: char) -> bool {
        let n = self.nfa.states.len();
        let mut next = vec![false; n];
        let mut fired = false;
        for i in 0..n {
            if self.active[i] {
                if let NState::Char(matcher, target) = &self.nfa.states[i] {
                    if matcher.matches(ch) {
                        next[*target] = true;
                        fired = true;
                    }
                }
            }
        }
        if !fired {
            return false;
        }
        self.active = closure(&self.nfa, &next, self.pos + 1);
        self.pos += 1;
        self.accepted = self.active[self.nfa.accept];
        true
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(tokens: &[&str]) -> Vec<String> {
        tokens.iter().map(|s| s.to_string()).collect()
    }

    fn allowed(mask: &[bool], vocab: &[String], token: &str) -> bool {
        vocab
            .iter()
            .position(|t| t == token)
            .map(|i| mask[i])
            .unwrap_or(false)
    }

    #[test]
    fn json_object_sequence_mask() {
        let schema = r#"{
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"}
            },
            "required": ["name", "age"]
        }"#;
        let mut state = GuidedState::new(&GuidedMode::Json(schema.to_string())).unwrap();
        let v = vocab(&[
            "{", "}", "[", ":", ",", "\"", "name", "age", "Alice", "bogus", "42", "7", "true",
            "null",
        ]);

        // Root expects an object value.
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "{"));
        assert!(!allowed(&m, &v, "["));
        assert!(!allowed(&m, &v, "\""));
        assert!(!allowed(&m, &v, "42"));

        state.advance("{");
        let m = state.mask(&v);
        assert!(!allowed(&m, &v, "}"), "required keys not emitted yet");
        assert!(allowed(&m, &v, "\""));

        // Key: only declared property names are viable prefixes.
        state.advance("\"");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "name"));
        assert!(allowed(&m, &v, "age"));
        assert!(!allowed(&m, &v, "bogus"));

        state.advance("name");
        state.advance("\"");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, ":"));
        assert!(!allowed(&m, &v, "42"));

        state.advance(":");
        let m = state.mask(&v);
        assert!(
            allowed(&m, &v, "\""),
            "a string value must start with a quote"
        );
        assert!(!allowed(&m, &v, "42"));
        assert!(!allowed(&m, &v, "true"));

        state.advance("\"");
        state.advance("Alice");
        state.advance("\"");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, ","));
        assert!(!allowed(&m, &v, "}"), "age is still required");

        state.advance(",");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "\""));
        assert!(!allowed(&m, &v, "}"), "no trailing comma");

        state.advance("\"");
        state.advance("age");
        state.advance("\"");
        state.advance(":");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "42"));
        assert!(allowed(&m, &v, "7"));
        assert!(!allowed(&m, &v, "\""));
        assert!(!allowed(&m, &v, "true"));
        assert!(!allowed(&m, &v, "null"));

        state.advance("42");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "}"), "all required keys are present");
        assert!(!state.is_complete());

        state.advance("}");
        assert!(state.is_complete());
    }

    #[test]
    fn regex_digits_accept_reject() {
        let mut state = GuidedState::new(&GuidedMode::Regex(r"\d{3}-\d{2}".to_string())).unwrap();
        let v = vocab(&["123", "12", "12a", "-", "45", "4", "4x", "456", "7890"]);

        let m = state.mask(&v);
        assert!(allowed(&m, &v, "123"));
        assert!(allowed(&m, &v, "12"), "prefix of a valid match");
        assert!(!allowed(&m, &v, "12a"));
        assert!(!allowed(&m, &v, "-"));
        assert!(allowed(&m, &v, "45"), "two digits are a valid prefix");
        assert!(allowed(&m, &v, "456"), "three digits are a valid prefix");
        assert!(!allowed(&m, &v, "7890"), "too many leading digits");

        state.advance("123");
        state.advance("-");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "45"));
        assert!(allowed(&m, &v, "4"));
        assert!(!allowed(&m, &v, "4x"));
        assert!(allowed(&m, &v, "12"), "two digits complete the suffix");
        assert!(!state.is_complete());

        state.advance("45");
        assert!(state.is_complete());
    }

    #[test]
    fn regex_class_alt_and_anchors() {
        let mut state =
            GuidedState::new(&GuidedMode::Regex(r"^(cat|dog)[0-9]+$".to_string())).unwrap();
        let v = vocab(&["cat", "dog", "cat1", "catx", "1", "x", "cat12"]);

        let m = state.mask(&v);
        assert!(allowed(&m, &v, "cat"));
        assert!(allowed(&m, &v, "dog"));
        assert!(allowed(&m, &v, "cat1"));
        assert!(allowed(&m, &v, "cat12"));
        assert!(!allowed(&m, &v, "1"));
        assert!(!allowed(&m, &v, "catx"));

        state.advance("cat");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "1"));
        assert!(
            !allowed(&m, &v, "cat12"),
            "a second 'cat' cannot extend the digit state"
        );
        assert!(!allowed(&m, &v, "x"));

        state.advance("12");
        assert!(state.is_complete());
    }

    #[test]
    fn apply_mask_test() {
        let mut logits = [1.0f32, 2.0, 3.0];
        apply_mask(&mut logits, &[true, false, true]);
        assert_eq!(logits[0], 1.0);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[2], 3.0);

        // A short mask fail-safes to "disallowed" for the missing entries.
        let mut logits = [1.0f32, 2.0, 3.0];
        apply_mask(&mut logits, &[true]);
        assert_eq!(logits[0], 1.0);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[2], f32::NEG_INFINITY);
    }

    #[test]
    fn ebnf_grammar_mask() {
        let grammar = r#"num = "1" "2" | "3";"#;
        let mut state = GuidedState::new(&GuidedMode::Ebnf(grammar.to_string())).unwrap();
        let v = vocab(&["1", "3", "2", "x", "12", "31"]);
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "1"), "EBNF start should allow '1'");
        assert!(allowed(&m, &v, "3"), "EBNF start should allow '3'");
        assert!(!allowed(&m, &v, "x"), "EBNF should reject unrelated token");
        state.advance("1");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "2"), "after '1' EBNF should allow '2'");
        state.advance("2");
        assert!(
            state.is_complete(),
            "EBNF grammar should be complete after '12'"
        );
    }

    fn ebnf_rules_and_repeat() {
        let grammar = r#"digit = [0123456789]; code = "A" digit+;"#;
        let mut state = GuidedState::new(&GuidedMode::Ebnf(grammar.to_string())).unwrap();
        let v = vocab(&["A", "1", "2", "9", "x"]);
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "A"), "start rule should allow 'A'");
        state.advance("A");
        let m = state.mask(&v);
        assert!(allowed(&m, &v, "1"), "digit class should allow digits");
        assert!(!allowed(&m, &v, "x"), "digit class should reject letters");
    }

    fn is_json_valid_test() {
        assert!(is_json_valid(r#"{"a":1,"b":[true,null,"x"]}"#));
        assert!(is_json_valid("123"));
        assert!(is_json_valid("\"hello\\nworld\""));
        assert!(is_json_valid("  [1, 2, 3]  "));
        assert!(!is_json_valid("{a:1}"));
        assert!(!is_json_valid("[1,2,]"));
        assert!(!is_json_valid(""));
        assert!(!is_json_valid("true false"));
        assert!(!is_json_valid("{\"a\":}"));
    }

    #[test]
    fn unsupported_constructs_error() {
        assert!(GuidedState::new(&GuidedMode::Regex(r"(?=a)b".to_string())).is_err());
        assert!(GuidedState::new(&GuidedMode::Regex(r"\1".to_string())).is_err());
        assert!(GuidedState::new(&GuidedMode::Regex(r"a*?".to_string())).is_err());
        assert!(GuidedState::new(&GuidedMode::Json(r#"{"type":"weird"}"#.to_string())).is_err());
        assert!(GuidedState::new(&GuidedMode::Json("not json".to_string())).is_err());
    }
}
