//! Bounded, thread-safe in-memory audit log for HTTP requests.
//!
//! Every request handled by a hardened server contributes one [`AuditEvent`].
//! The log keeps at most `cap` events, evicting the oldest entry when full, so
//! long-running servers cannot grow it without bound.

use std::collections::VecDeque;
use std::sync::Mutex;

/// A single request's audit record.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AuditEvent {
    /// Unix timestamp in milliseconds.
    pub ts_ms: u64,
    pub request_id: String,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub client_ip: String,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub error_code: Option<String>,
}

/// A bounded FIFO of audit events shared across connection tasks.
pub struct AuditLog {
    events: Mutex<VecDeque<AuditEvent>>,
    cap: usize,
}

impl AuditLog {
    /// Create a log retaining at most `cap` events. A `cap` of zero discards
    /// everything, which effectively disables auditing.
    pub fn new(cap: usize) -> Self {
        Self {
            events: Mutex::new(VecDeque::with_capacity(cap)),
            cap,
        }
    }

    /// Append an event, evicting the oldest entry when the log is full.
    pub fn record(&self, event: AuditEvent) {
        if self.cap == 0 {
            return;
        }
        // A poisoned mutex means a prior panic while holding it; dropping the
        // event is preferable to crashing a request handler.
        if let Ok(mut events) = self.events.lock() {
            if events.len() >= self.cap {
                events.pop_front();
            }
            events.push_back(event);
        }
    }

    /// Return up to `n` most-recent events, oldest of that selection first.
    pub fn recent(&self, n: usize) -> Vec<AuditEvent> {
        match self.events.lock() {
            Ok(events) => events
                .iter()
                .rev()
                .take(n)
                .cloned()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Serialize all retained events as newline-delimited JSON.
    pub fn to_json_lines(&self) -> String {
        match self.events.lock() {
            Ok(events) => {
                let mut out = String::new();
                for event in events.iter() {
                    if let Ok(line) = serde_json::to_string(event) {
                        out.push_str(&line);
                        out.push('\n');
                    }
                }
                out
            }
            Err(_) => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(id: &str) -> AuditEvent {
        AuditEvent {
            ts_ms: 1,
            request_id: id.to_owned(),
            method: "GET".to_owned(),
            path: "/health".to_owned(),
            status: 200,
            client_ip: "127.0.0.1".to_owned(),
            tokens_in: 2,
            tokens_out: 3,
            error_code: None,
        }
    }

    #[test]
    fn log_is_bounded_and_fifo() {
        let log = AuditLog::new(2);
        log.record(event("a"));
        log.record(event("b"));
        log.record(event("c"));

        let recent = log.recent(10);
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].request_id, "b");
        assert_eq!(recent[1].request_id, "c");
    }

    #[test]
    fn recent_respects_requested_count() {
        let log = AuditLog::new(5);
        log.record(event("a"));
        log.record(event("b"));
        assert_eq!(log.recent(1)[0].request_id, "b");
    }

    #[test]
    fn zero_capacity_discards_events() {
        let log = AuditLog::new(0);
        log.record(event("a"));
        assert!(log.recent(10).is_empty());
        assert!(log.to_json_lines().is_empty());
    }

    #[test]
    fn json_lines_are_newline_delimited_and_parseable() {
        let log = AuditLog::new(4);
        log.record(event("a"));
        log.record(event("b"));
        let lines = log.to_json_lines();
        assert_eq!(lines.lines().count(), 2);
        for line in lines.lines() {
            let parsed: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(parsed["method"], "GET");
            assert_eq!(parsed["tokens_out"], 3);
            assert!(parsed["error_code"].is_null());
        }
    }
}
