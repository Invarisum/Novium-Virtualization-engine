//! Prometheus-compatible metric primitives.
//!
//! Both types are dependency-free and emit the Prometheus text exposition
//! format, so the output can be served to a scraper without a metrics runtime.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Mutex;

/// A cumulative histogram backed by a fixed set of upper bounds ("buckets").
///
/// Bounds are inclusive: an observation of exactly `b` is counted in the
/// bucket with upper bound `b`. The implicit `+Inf` bucket is added at render
/// time rather than stored.
#[derive(Debug, Clone)]
pub struct Histogram {
    buckets: Vec<f64>,
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    /// Creates a histogram from a list of bucket upper bounds.
    ///
    /// Bounds are sorted, de-duplicated and stripped of non-finite values so
    /// the cumulative buckets are always well ordered.
    pub fn new(mut buckets: Vec<f64>) -> Self {
        buckets.retain(|bound| bound.is_finite());
        buckets.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
        buckets.dedup_by(|left, right| left == right);
        let bucket_count = buckets.len();

        Self {
            buckets,
            counts: vec![0u64; bucket_count],
            sum: 0.0,
            count: 0,
        }
    }

    /// Records one finite observation. Non-finite values are ignored.
    pub fn observe(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }

        for (bound, count) in self.buckets.iter().zip(self.counts.iter_mut()) {
            if value <= *bound {
                *count += 1;
            }
        }

        self.sum += value;
        self.count += 1;
    }

    /// Total number of observations recorded so far.
    pub fn len(&self) -> u64 {
        self.count
    }

    /// Returns `true` when no observations have been recorded.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Sum of all observations recorded so far.
    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// Number of configured finite buckets (excluding the implicit `+Inf`).
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    /// Renders the histogram in the Prometheus text exposition format.
    pub fn render(&self, name: &str, help: &str) -> String {
        let mut out = String::new();

        out.push_str("# HELP ");
        out.push_str(name);
        out.push(' ');
        out.push_str(help);
        out.push('\n');

        out.push_str("# TYPE ");
        out.push_str(name);
        out.push_str(" histogram\n");

        for (bound, count) in self.buckets.iter().zip(self.counts.iter()) {
            let line = format!("{}_bucket{{le=\"{}\"}} {}\n", name, bound, count);
            out.push_str(&line);
        }
        out.push_str(&format!("{}_bucket{{le=\"+Inf\"}} {}\n", name, self.count));
        out.push_str(&format!("{}_sum {}\n", name, self.sum));
        out.push_str(&format!("{}_count {}\n", name, self.count));

        out
    }

    /// Estimates the `q`-th quantile (`0.0..=1.0`) by linear interpolation
    /// within the containing cumulative bucket.
    ///
    /// Returns `0.0` for an empty histogram and clamps out-of-range quantiles.
    /// When the rank falls in the implicit `+Inf` bucket, the highest finite
    /// bound is returned instead of infinity.
    pub fn quantile(&self, q: f64) -> f64 {
        if self.count == 0 || self.buckets.is_empty() {
            return 0.0;
        }

        let q = if q.is_nan() {
            0.0
        } else if q < 0.0 {
            0.0
        } else if q > 1.0 {
            1.0
        } else {
            q
        };
        let target = q * self.count as f64;

        let mut previous_count = 0u64;
        let mut previous_bound = 0.0f64;

        for (index, bound) in self.buckets.iter().enumerate() {
            let cumulative = self.counts[index];
            if (cumulative as f64) >= target {
                let added = cumulative - previous_count;
                if added == 0 {
                    return *bound;
                }
                let fraction = (target - previous_count as f64) / added as f64;
                return previous_bound + fraction * (*bound - previous_bound);
            }
            previous_count = cumulative;
            previous_bound = *bound;
        }

        self.buckets[self.buckets.len() - 1]
    }
}

/// A counter metric keyed by an arbitrary, opaque label-set string.
///
/// `labels` is inserted verbatim inside the braces of the exposition format,
/// so callers should pass a valid Prometheus label set such as
/// `code="200",method="GET"`. Keys are sorted before rendering to keep the
/// output stable across scrapes.
#[derive(Debug)]
pub struct CounterVec {
    map: Mutex<HashMap<String, u64>>,
}

impl Default for CounterVec {
    fn default() -> Self {
        Self::new()
    }
}

impl CounterVec {
    /// Creates an empty counter vector.
    pub fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
        }
    }

    /// Increments the counter for `labels` by one.
    pub fn inc(&self, labels: &str) {
        self.inc_by(labels, 1);
    }

    /// Increments the counter for `labels` by `by`.
    pub fn inc_by(&self, labels: &str, by: u64) {
        let mut map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *map.entry(labels.to_owned()).or_insert(0) += by;
    }

    /// Returns the current value for `labels` (`0` if never incremented).
    pub fn get(&self, labels: &str) -> u64 {
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.get(labels).copied().unwrap_or(0)
    }

    /// Number of distinct label sets currently tracked.
    pub fn len(&self) -> usize {
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.len()
    }

    /// Returns `true` when no label sets have been recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Renders the counter in the Prometheus text exposition format.
    pub fn render(&self, name: &str, help: &str) -> String {
        let map = self
            .map
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut labels: Vec<&String> = map.keys().collect();
        labels.sort();

        let mut out = String::new();

        out.push_str("# HELP ");
        out.push_str(name);
        out.push(' ');
        out.push_str(help);
        out.push('\n');

        out.push_str("# TYPE ");
        out.push_str(name);
        out.push_str(" counter\n");

        for label in labels {
            let value = map.get(label).copied().unwrap_or(0);
            let line = format!("{}{{{}}} {}\n", name, label, value);
            out.push_str(&line);
        }

        out
    }
}
