//! Lightweight in-process token-bucket rate limiting.
//!
//! A [`TokenBucket`] is a single bucket; a [`RateLimiter`] keeps one bucket per
//! arbitrary key (for example a client IP address) and can periodically evict
//! idle buckets so the key map does not grow without bound.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A classic token bucket: `capacity` tokens, refilled `refill_per_s` times per
/// second. Both mutexes are only held for the duration of a single take.
pub struct TokenBucket {
    capacity: f64,
    refill_per_s: f64,
    tokens: Mutex<f64>,
    last: Mutex<Instant>,
}

impl TokenBucket {
    /// Create a full bucket.
    pub fn new(capacity: f64, refill_per_s: f64) -> Self {
        Self {
            capacity,
            refill_per_s,
            tokens: Mutex::new(capacity),
            last: Mutex::new(Instant::now()),
        }
    }

    /// Try to consume `n` tokens, returning whether they were available.
    ///
    /// `n` is generic so callers may pass either an integer count or a fractional
    /// `f64` (for weighted requests).
    pub fn try_take<T: Into<f64>>(&self, n: T) -> bool {
        let n = n.into();
        // Lock order is always last -> tokens; cleanup() obeys the same order.
        let mut last = self.last.lock().unwrap();
        let mut tokens = self.tokens.lock().unwrap();

        let now = Instant::now();
        let elapsed = now.duration_since(*last).as_secs_f64();
        *tokens = (*tokens + elapsed * self.refill_per_s).min(self.capacity);
        *last = now;

        if *tokens >= n {
            *tokens -= n;
            true
        } else {
            false
        }
    }

    /// Time elapsed since the last take/refill, used by [`RateLimiter::cleanup`].
    fn idle_for(&self) -> Duration {
        self.last.lock().unwrap().elapsed()
    }
}

/// A map of per-key token buckets.
pub struct RateLimiter {
    capacity: f64,
    refill_per_s: f64,
    buckets: Mutex<HashMap<String, TokenBucket>>,
}

impl RateLimiter {
    /// Create a limiter whose keys each start with a full bucket.
    pub fn new(capacity: f64, refill_per_s: f64) -> Self {
        Self {
            capacity,
            refill_per_s,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Consume `n` tokens from the bucket belonging to `key`.
    pub fn try_take_for<T: Into<f64>>(&self, key: &str, n: T) -> bool {
        let n = n.into();
        let mut buckets = self.buckets.lock().unwrap();
        let bucket = buckets
            .entry(key.to_owned())
            .or_insert_with(|| TokenBucket::new(self.capacity, self.refill_per_s));
        bucket.try_take(n)
    }

    /// Evict buckets that have been idle for more than five minutes.
    ///
    /// Call this periodically to bound memory when many distinct keys are seen.
    pub fn cleanup(&self) {
        const MAX_IDLE: Duration = Duration::from_secs(300);
        let mut buckets = self.buckets.lock().unwrap();
        buckets.retain(|_, bucket| bucket.idle_for() < MAX_IDLE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burst_then_refill() {
        // Two tokens available immediately, refilling at 100 tokens/second.
        let bucket = TokenBucket::new(2.0, 100.0);
        assert!(bucket.try_take(1.0));
        assert!(bucket.try_take(1.0));
        // Bucket is drained: the next take must fail.
        assert!(!bucket.try_take(1.0));

        // ~30ms replenishes roughly three tokens (capped at capacity 2).
        std::thread::sleep(Duration::from_millis(30));
        assert!(bucket.try_take(1.0));
        assert!(bucket.try_take(1.0));
        assert!(!bucket.try_take(1.0));
    }

    #[test]
    fn key_isolation() {
        let limiter = RateLimiter::new(1.0, 0.0);
        assert!(limiter.try_take_for("alice", 1.0));
        assert!(!limiter.try_take_for("alice", 1.0));
        // A different key has its own, untouched bucket.
        assert!(limiter.try_take_for("bob", 1.0));
        assert!(!limiter.try_take_for("bob", 1.0));

        // cleanup() must not disturb live buckets.
        limiter.cleanup();
        assert!(!limiter.try_take_for("alice", 1.0));
    }
}
