//! Dependency-free observability primitives for the Novium stack.
//!
//! [`metrics`] provides Prometheus-compatible counters and histograms, while
//! [`trace`] provides W3C Trace Context propagation and lightweight span
//! timing. Neither module pulls in any runtime dependency.

pub mod metrics;
pub mod trace;

#[cfg(test)]
mod tests;

pub use metrics::{CounterVec, Histogram};
pub use trace::{SpanEvent, SpanTimer, TraceContext};
