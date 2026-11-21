//! W3C Trace Context propagation and lightweight span timing.
//!
//! [`TraceContext::from_headers`] accepts the standard `traceparent` header
//! as well as an `x-request-id` fallback, and [`TraceContext::to_headers`]
//! produces the header a downstream service needs to continue the trace.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const TRACEPARENT_VERSION: &str = "00";

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn now_nanos() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos() as u64,
        Err(error) => error.duration().as_nanos() as u64,
    }
}

fn next_id() -> u64 {
    let sequence = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let id = now_nanos() ^ sequence.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if id == 0 {
        1
    } else {
        id
    }
}

fn new_trace_id() -> u128 {
    let high = (now_nanos() as u128) << 64;
    let low = next_id() as u128;
    high | low
}

fn parse_hex_u128(text: &str) -> Option<u128> {
    if text.is_empty() || text.len() > 32 {
        return None;
    }
    u128::from_str_radix(text, 16).ok()
}

fn parse_hex_u64(text: &str) -> Option<u64> {
    if text.is_empty() || text.len() > 16 {
        return None;
    }
    u64::from_str_radix(text, 16).ok()
}

/// Stable mixing hash used to derive a trace id from an opaque request id.
fn hash_request_id(value: &str) -> u128 {
    let mut hash: u128 = 0x6c62_272e_07bb_0142_a142_8c2d_2455_0f2d;
    for byte in value.as_bytes() {
        hash ^= *byte as u128;
        hash = hash.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    if hash == 0 {
        1
    } else {
        hash
    }
}

/// A W3C trace context: a 128-bit trace id, a 64-bit span id and an optional
/// parent span id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceContext {
    trace_id: u128,
    span_id: u64,
    parent: Option<u64>,
}

impl Default for TraceContext {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceContext {
    /// Creates a new root context with freshly generated identifiers.
    pub fn new() -> Self {
        Self {
            trace_id: new_trace_id(),
            span_id: next_id(),
            parent: None,
        }
    }

    /// Builds a context from inbound HTTP-style headers.
    ///
    /// A valid `traceparent` (`version-traceid-parentid-flags`) is preferred.
    /// The span id in the header becomes the local span's parent, while a new
    /// local span id is generated. When no valid `traceparent` is present, an
    /// `x-request-id` is hashed into a stable trace id. Otherwise a brand new
    /// root context is returned.
    pub fn from_headers(headers: &[(String, String)]) -> Self {
        let mut traceparent: Option<&str> = None;
        let mut request_id: Option<&str> = None;

        for (name, value) in headers {
            let lower = name.to_ascii_lowercase();
            if lower == "traceparent" && traceparent.is_none() {
                traceparent = Some(value);
            } else if lower == "x-request-id" && request_id.is_none() {
                request_id = Some(value);
            }
        }

        if let Some(header) = traceparent {
            let parts: Vec<&str> = header.trim().split('-').collect();
            let valid_shape = parts.len() == 4
                && parts[0].len() == 2
                && parts[1].len() == 32
                && parts[2].len() == 16
                && parts[3].len() == 2;
            if valid_shape {
                if let (Some(trace_id), Some(parent_id)) =
                    (parse_hex_u128(parts[1]), parse_hex_u64(parts[2]))
                {
                    if trace_id != 0 && parent_id != 0 {
                        return Self {
                            trace_id,
                            span_id: next_id(),
                            parent: Some(parent_id),
                        };
                    }
                }
            }
        }

        if let Some(request_id) = request_id {
            if !request_id.is_empty() {
                return Self {
                    trace_id: hash_request_id(request_id),
                    span_id: next_id(),
                    parent: None,
                };
            }
        }

        Self::new()
    }

    /// Returns the headers that propagate this context downstream.
    pub fn to_headers(&self) -> Vec<(String, String)> {
        let trace = format!("{:032x}", self.trace_id);
        let span = format!("{:016x}", self.span_id);
        let header = format!("{}-{}-{}-01", TRACEPARENT_VERSION, trace, span);
        vec![("traceparent".to_owned(), header)]
    }

    /// Creates a child context that shares the trace id and points at this
    /// span as its parent.
    pub fn child(&self) -> Self {
        Self {
            trace_id: self.trace_id,
            span_id: next_id(),
            parent: Some(self.span_id),
        }
    }

    /// The 128-bit trace id.
    pub fn trace_id(&self) -> u128 {
        self.trace_id
    }

    /// The 64-bit span id.
    pub fn span_id(&self) -> u64 {
        self.span_id
    }

    /// The parent span id, if this context was propagated or is a child.
    pub fn parent(&self) -> Option<u64> {
        self.parent
    }

    /// Serializes the context as a compact JSON object with lower-case hex ids.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"trace_id\":\"");
        out.push_str(&format!("{:032x}", self.trace_id));
        out.push_str("\",\"span_id\":\"");
        out.push_str(&format!("{:016x}", self.span_id));
        out.push_str("\",\"parent\":");
        match self.parent {
            Some(id) => {
                out.push('"');
                out.push_str(&format!("{:016x}", id));
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push('}');
        out
    }
}

/// A completed span, ready to be logged or exported.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanEvent {
    pub name: String,
    pub duration_ms: f64,
    pub trace_id: u128,
    pub span_id: u64,
}

/// A running timer for a named span.
#[derive(Debug)]
pub struct SpanTimer {
    start: Instant,
    name: String,
    trace_id: u128,
    span_id: u64,
}

impl SpanTimer {
    /// Starts a timer for `name` using a fresh root context.
    pub fn new(name: impl Into<String>) -> Self {
        let context = TraceContext::new();
        Self::with_context(name, &context)
    }

    /// Starts a timer for `name` attached to an existing context.
    pub fn with_context(name: impl Into<String>, context: &TraceContext) -> Self {
        Self {
            start: Instant::now(),
            name: name.into(),
            trace_id: context.trace_id,
            span_id: context.span_id,
        }
    }

    /// The span's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Stops the timer and returns the completed span event.
    pub fn finish(&self) -> SpanEvent {
        SpanEvent {
            name: self.name.clone(),
            duration_ms: self.start.elapsed().as_secs_f64() * 1000.0,
            trace_id: self.trace_id,
            span_id: self.span_id,
        }
    }
}
