//! Load balancing and replica health tracking for inference backends.
//!
//! This crate is a library only: it does not expose an HTTP endpoint. Callers
//! own the transport layer and use [`LoadBalancer::pick`] to select a replica
//! for each request, then feed the outcome back with [`LoadBalancer::report`].
//!
//! ```
//! use novium_virt_router::{Endpoint, LoadBalancer, Policy};
//!
//! let lb = LoadBalancer::new(Policy::PowerOfTwo);
//! lb.add(Endpoint { id: "a".into(), url: "http://a:9000".into(), weight: 1.0 });
//! lb.add(Endpoint { id: "b".into(), url: "http://b:9000".into(), weight: 1.0 });
//! if let Some(ep) = lb.pick("session-42") {
//!     lb.report(&ep.id, 1, 12.5, true);
//! }
//! ```

mod balancer;
mod consistent;
mod health;

pub use balancer::{
    BalancerStats, ExpertBalanceError, ExpertBalanceStats, ExpertBalancer, ExpertLoad, LoadBalancer,
};
pub use consistent::{
    build_ring, hash_ring_key, lookup, ring_index, virtual_node_key, VIRTUAL_NODES,
};
pub use health::HealthTracker;

/// A single inference replica.
#[derive(Debug, Clone)]
pub struct Endpoint {
    /// Stable identifier used by `remove`/`report` and as the hash-ring key.
    pub id: String,
    /// Base URL the caller should use for requests.
    pub url: String,
    /// Relative weight; values <= 0 are treated as a tiny positive weight.
    pub weight: f32,
}

/// Replica selection strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Simple rotating order over the healthy replicas.
    RoundRobin,
    /// Replica with the lowest `inflight / weight` ratio.
    LeastInflight,
    /// Sample two replicas from a deterministic hash of the key and choose
    /// the one with the lower reported inflight count (the "power of two
    /// choices" heuristic).
    PowerOfTwo,
    /// Stable FNV hash ring with [`VIRTUAL_NODES`] virtual nodes per replica.
    ConsistentHash,
    /// Smooth weighted round robin using a per-replica accumulator.
    Weighted,
}

/// A replica is considered unhealthy after this many reported failures.
pub(crate) const DEFAULT_MAX_FAILURES: u64 = 3;
/// A replica is considered stale if it has not seen a success within this long.
pub(crate) const DEFAULT_STALE_MS: u64 = 30_000;
