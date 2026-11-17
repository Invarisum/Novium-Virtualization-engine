//! Lock-free replica health bookkeeping.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{DEFAULT_MAX_FAILURES, DEFAULT_STALE_MS};

/// Wall clock in milliseconds since the Unix epoch.
pub(crate) fn now_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis() as u64,
        Err(e) => e.duration().as_millis() as u64,
    }
}

/// Counters describing the recent health of one replica.
///
/// All fields are atomic so a [`HealthTracker`] can be shared between threads
/// without a lock. A freshly created tracker is considered healthy until it
/// accumulates `max_failures` failures or goes stale.
#[derive(Debug)]
pub struct HealthTracker {
    pub failures: AtomicU64,
    pub successes: AtomicU64,
    pub last_ok: AtomicU64,
}

impl HealthTracker {
    /// Creates a tracker whose `last_ok` is the current time.
    pub fn new() -> Self {
        Self {
            failures: AtomicU64::new(0),
            successes: AtomicU64::new(0),
            last_ok: AtomicU64::new(now_ms()),
        }
    }

    /// Records the outcome of a request against this replica.
    pub fn record(&self, ok: bool) {
        if ok {
            self.successes.fetch_add(1, Ordering::Relaxed);
            self.last_ok.store(now_ms(), Ordering::Relaxed);
            // A success breaks the run of consecutive failures.
            self.failures.store(0, Ordering::Relaxed);
        } else {
            self.failures.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Returns true when the replica has fewer than `max_failures`
    /// consecutive failures and has seen a success within the last `stale_ms`
    /// milliseconds.
    pub fn is_healthy(&self, now_ms: u64, max_failures: u64, stale_ms: u64) -> bool {
        if self.failures.load(Ordering::Relaxed) >= max_failures {
            return false;
        }
        let last_ok = self.last_ok.load(Ordering::Relaxed);
        now_ms.saturating_sub(last_ok) <= stale_ms
    }

    /// Smooth success ratio in `(0, 1)`; `0.5` with no observations.
    pub fn score(&self) -> f64 {
        let s = self.successes.load(Ordering::Relaxed) as f64;
        let f = self.failures.load(Ordering::Relaxed) as f64;
        (s + 1.0) / (s + f + 2.0)
    }

    /// Convenience wrapper using the crate's default thresholds.
    pub fn is_healthy_now(&self) -> bool {
        self.is_healthy(now_ms(), DEFAULT_MAX_FAILURES, DEFAULT_STALE_MS)
    }
}

impl Default for HealthTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_transitions_to_unhealthy_after_threshold() {
        let h = HealthTracker::new();
        let now = now_ms();
        assert!(h.is_healthy(now, 3, 30_000));
        assert!((h.score() - 0.5).abs() < f64::EPSILON);

        h.record(false);
        h.record(false);
        assert!(h.is_healthy(now, 3, 30_000));
        h.record(false);
        assert!(!h.is_healthy(now, 3, 30_000));

        h.record(true);
        assert!(h.is_healthy(now, 3, 30_000));
        assert!(h.score() > 0.5);
    }

    #[test]
    fn tracker_detects_stale_replicas() {
        let h = HealthTracker {
            failures: AtomicU64::new(0),
            successes: AtomicU64::new(0),
            last_ok: AtomicU64::new(1_000_000),
        };
        assert!(h.is_healthy(1_000_005, 3, 10));
        assert!(!h.is_healthy(1_000_020, 3, 10));
    }
}
