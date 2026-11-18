//! Liveness / readiness state shared with the HTTP serving layer.
//!
//! `HealthState` is cheap to share behind an `Arc` and is updated by the
//! embedding application. `snapshot()` produces the serializable view used by
//! the `/health` and `/ready` endpoints.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use serde::Serialize;

use novium_virt_build_info::BUILD_INFO;

/// Mutable health state. All probes are lock-free except the error string.
pub struct HealthState {
    ready: AtomicBool,
    live: AtomicBool,
    last_error: Mutex<Option<String>>,
    started: Instant,
}

impl Default for HealthState {
    fn default() -> Self {
        Self::new()
    }
}

impl HealthState {
    /// Create a fresh state: both live and ready, with no recorded error.
    pub fn new() -> Self {
        Self {
            ready: AtomicBool::new(true),
            live: AtomicBool::new(true),
            last_error: Mutex::new(None),
            started: Instant::now(),
        }
    }

    pub fn set_ready(&self, ready: bool) {
        self.ready.store(ready, Ordering::SeqCst);
    }

    pub fn set_live(&self, live: bool) {
        self.live.store(live, Ordering::SeqCst);
    }

    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::SeqCst)
    }

    pub fn is_live(&self) -> bool {
        self.live.load(Ordering::SeqCst)
    }

    /// Record the most recent error, surfaced in [`HealthSnapshot::last_error`].
    pub fn set_error(&self, message: impl Into<String>) {
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = Some(message.into());
        }
    }

    /// Clear any previously recorded error.
    pub fn clear_error(&self) {
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = None;
        }
    }

    /// Capture a consistent, serializable view of the current health.
    pub fn snapshot(&self) -> HealthSnapshot {
        let ready = self.is_ready();
        let live = self.is_live();
        let last_error = match self.last_error.lock() {
            Ok(guard) => (*guard).clone(),
            Err(_) => None,
        };

        let mut checks = BTreeMap::new();
        checks.insert("ready".to_string(), ready);
        checks.insert("live".to_string(), live);
        checks.insert("error".to_string(), last_error.is_none());

        let status = if !live {
            "unavailable"
        } else if !ready {
            "warming_up"
        } else {
            "ok"
        };

        HealthSnapshot {
            status: status.to_string(),
            ready,
            live,
            uptime_seconds: self.started.elapsed().as_secs(),
            version: BUILD_INFO.version,
            last_error,
            checks,
        }
    }
}

/// Serializable view returned by [`HealthState::snapshot`].
#[derive(Debug, Clone, Serialize)]
pub struct HealthSnapshot {
    pub status: String,
    pub ready: bool,
    pub live: bool,
    pub uptime_seconds: u64,
    pub version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    pub checks: BTreeMap<String, bool>,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_reports_defaults_and_changes() {
        let state = HealthState::new();
        let snap = state.snapshot();
        assert!(snap.ready);
        assert!(snap.live);
        assert_eq!(snap.status, "ok");
        assert!(snap.last_error.is_none());
        assert_eq!(snap.checks.get("ready"), Some(&true));

        state.set_ready(false);
        state.set_error("model loading");
        let snap = state.snapshot();
        assert!(!snap.ready);
        assert_eq!(snap.status, "warming_up");
        assert_eq!(snap.last_error.as_deref(), Some("model loading"));
        assert_eq!(snap.checks.get("error"), Some(&false));

        state.clear_error();
        state.set_live(false);
        let snap = state.snapshot();
        assert_eq!(snap.status, "unavailable");
        assert!(snap.last_error.is_none());
        assert_eq!(snap.checks.get("live"), Some(&false));
    }

    #[test]
    fn snapshot_serializes_to_json() {
        let value = serde_json::to_value(HealthState::new().snapshot()).unwrap();
        assert_eq!(value["status"], "ok");
        assert_eq!(value["version"].as_str(), Some(BUILD_INFO.version));
        assert!(value["uptime_seconds"].is_u64());
        assert_eq!(value["checks"]["ready"], true);
        assert!(value.get("last_error").is_none());
    }
}
