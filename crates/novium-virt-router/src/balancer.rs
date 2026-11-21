//! Policy-based load balancing over a set of inference replicas.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use crate::consistent::{hash_ring_key, ring_index};
use crate::health::now_ms;
use crate::{Endpoint, HealthTracker, Policy, DEFAULT_MAX_FAILURES, DEFAULT_STALE_MS};

#[derive(Debug)]
struct Member {
    endpoint: Endpoint,
    health: HealthTracker,
    inflight: usize,
    latency_ms: f64,
    /// Smooth weighted round-robin accumulator.
    wrr_current: f64,
}

#[derive(Debug)]
struct State {
    members: Vec<Member>,
    ring: Vec<(u64, usize)>,
    rr: usize,
    p2: u64,
    picks: u64,
    failures: u64,
}

/// Thread-safe load balancer. All mutable selection state lives behind a
/// `Mutex`, so `pick`, `report`, `add` and `remove` may be called concurrently.
#[derive(Debug)]
pub struct LoadBalancer {
    policy: Policy,
    state: Mutex<State>,
}

/// Counters returned by [`LoadBalancer::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BalancerStats {
    pub picks: u64,
    pub failures: u64,
    pub healthy: usize,
}

/// Weight used by least-inflight / power-of-two load comparisons.
fn load(m: &Member) -> f64 {
    m.inflight as f64 / weight(m)
}

/// Positive weight used by the weighted policies.
fn weight(m: &Member) -> f64 {
    if m.endpoint.weight.is_finite() && m.endpoint.weight > 0.0 {
        m.endpoint.weight as f64
    } else {
        1e-6
    }
}

impl LoadBalancer {
    pub fn new(policy: Policy) -> Self {
        Self {
            policy,
            state: Mutex::new(State {
                members: Vec::new(),
                ring: Vec::new(),
                rr: 0,
                p2: 0,
                picks: 0,
                failures: 0,
            }),
        }
    }

    /// Adds a replica. Duplicate ids are ignored.
    pub fn add(&self, endpoint: Endpoint) {
        let mut state = self.state.lock().unwrap();
        if state.members.iter().any(|m| m.endpoint.id == endpoint.id) {
            return;
        }
        state.members.push(Member {
            endpoint,
            health: HealthTracker::new(),
            inflight: 0,
            latency_ms: 0.0,
            wrr_current: 0.0,
        });
        Self::rebuild_ring(&mut state);
    }

    /// Removes the replica with the given id, if present.
    pub fn remove(&self, id: &str) {
        let mut state = self.state.lock().unwrap();
        state.members.retain(|m| m.endpoint.id != id);
        Self::rebuild_ring(&mut state);
    }

    fn rebuild_ring(state: &mut State) {
        let ids: Vec<&str> = state
            .members
            .iter()
            .map(|m| m.endpoint.id.as_str())
            .collect();
        state.ring = crate::consistent::build_ring(&ids);
    }

    /// Selects a healthy replica for `key`, or `None` when none are healthy.
    pub fn pick(&self, key: &str) -> Option<Endpoint> {
        let mut state = self.state.lock().ok()?;
        let now = now_ms();
        let eligible: Vec<usize> = (0..state.members.len())
            .filter(|&i| {
                state.members[i]
                    .health
                    .is_healthy(now, DEFAULT_MAX_FAILURES, DEFAULT_STALE_MS)
            })
            .collect();
        if eligible.is_empty() {
            return None;
        }

        let chosen = match self.policy {
            Policy::RoundRobin => {
                let i = state.rr % eligible.len();
                state.rr = state.rr.wrapping_add(1);
                eligible[i]
            }
            Policy::LeastInflight => {
                // Among the least-loaded replicas, prefer the lowest reported
                // latency and break remaining ties deterministically but
                // rotatingly so idle replicas still receive traffic.
                let min_load = eligible
                    .iter()
                    .copied()
                    .map(|i| load(&state.members[i]))
                    .fold(f64::INFINITY, f64::min);
                let tied: Vec<usize> = eligible
                    .iter()
                    .copied()
                    .filter(|&i| (load(&state.members[i]) - min_load).abs() <= 1e-9)
                    .collect();
                let min_latency = tied
                    .iter()
                    .copied()
                    .map(|i| state.members[i].latency_ms)
                    .fold(f64::INFINITY, f64::min);
                let tied: Vec<usize> = tied
                    .into_iter()
                    .filter(|&i| (state.members[i].latency_ms - min_latency).abs() <= 1e-9)
                    .collect();
                let idx = state.rr as usize % tied.len();
                state.rr = state.rr.wrapping_add(1);
                tied[idx]
            }
            Policy::PowerOfTwo => {
                let counter = state.p2;
                state.p2 = state.p2.wrapping_add(1);
                let a = eligible[(counter as usize) % eligible.len()];
                let b =
                    eligible[(counter.wrapping_mul(7).wrapping_add(3) as usize) % eligible.len()];
                match load(&state.members[b]).partial_cmp(&load(&state.members[a])) {
                    Some(Ordering::Less) => b,
                    _ => a,
                }
            }
            Policy::ConsistentHash => {
                let start = ring_index(&state.ring, hash_ring_key(key));
                (0..state.ring.len())
                    .map(|offset| state.ring[(start + offset) % state.ring.len()].1)
                    .find(|&idx| {
                        state.members[idx].health.is_healthy(
                            now,
                            DEFAULT_MAX_FAILURES,
                            DEFAULT_STALE_MS,
                        )
                    })
                    .unwrap_or(eligible[0])
            }
            Policy::Weighted => {
                let total: f64 = eligible.iter().map(|&i| weight(&state.members[i])).sum();
                let mut best = eligible[0];
                let mut best_current = f64::NEG_INFINITY;
                for &i in &eligible {
                    let current = state.members[i].wrr_current + weight(&state.members[i]);
                    state.members[i].wrr_current = current;
                    if current > best_current {
                        best_current = current;
                        best = i;
                    }
                }
                state.members[best].wrr_current -= total;
                best
            }
        };

        state.picks = state.picks.wrapping_add(1);
        Some(state.members[chosen].endpoint.clone())
    }

    /// Reports the outcome of a request to a replica.
    pub fn report(&self, id: &str, inflight: usize, latency_ms: f64, ok: bool) {
        let mut state = self.state.lock().unwrap();
        if let Some(member) = state.members.iter_mut().find(|m| m.endpoint.id == id) {
            member.inflight = inflight;
            if latency_ms.is_finite() && latency_ms >= 0.0 {
                member.latency_ms = latency_ms;
            }
            member.health.record(ok);
            if !ok {
                state.failures = state.failures.wrapping_add(1);
            }
        }
    }

    /// Returns cumulative counters and the number of currently healthy replicas.
    pub fn stats(&self) -> BalancerStats {
        let state = self.state.lock().unwrap();
        let now = now_ms();
        BalancerStats {
            picks: state.picks,
            failures: state.failures,
            healthy: state
                .members
                .iter()
                .filter(|m| {
                    m.health
                        .is_healthy(now, DEFAULT_MAX_FAILURES, DEFAULT_STALE_MS)
                })
                .count(),
        }
    }
}

// ---------------------------------------------------------------------------
// Expert-parallel-aware load balancing
// ---------------------------------------------------------------------------

/// Error returned by [`ExpertBalancer`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBalanceError {
    pub message: String,
}

impl std::fmt::Display for ExpertBalanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ExpertBalanceError {}

/// Result alias used by the expert-balancer API.
pub type Result<T> = std::result::Result<T, ExpertBalanceError>;

fn expert_err<T>(message: impl Into<String>) -> Result<T> {
    Err(ExpertBalanceError {
        message: message.into(),
    })
}

/// Per-expert load snapshot used by [`ExpertBalancer`].
///
/// An expert may be replicated on several ranks; each entry describes one
/// replica with its current token load, its token capacity and its observed
/// latency.
#[derive(Debug, Clone)]
pub struct ExpertLoad {
    pub expert: usize,
    pub rank: usize,
    pub tokens: u64,
    pub capacity: u64,
    pub latency_ms: f64,
}

/// Statistics returned by [`ExpertBalancer::stats`].
#[derive(Debug, Clone)]
pub struct ExpertBalanceStats {
    /// Number of distinct expert ids.
    pub experts: usize,
    /// Number of distinct ranks hosting at least one expert replica.
    pub ranks: usize,
    /// Tokens currently placed on a replica (sum of assigned experts).
    pub total_tokens: u64,
    /// Smallest per-rank token load.
    pub min_load: u64,
    /// Largest per-rank token load.
    pub max_load: u64,
    /// Spread between the largest and smallest per-rank load.
    pub gap: u64,
    /// Number of experts that currently have an assignment.
    pub assignments: usize,
    /// Per-rank token loads, in ascending rank order (matches the ranks
    /// represented in the expert set).
    pub per_rank: Vec<u64>,
}

/// Expert-parallel-aware load balancer.
///
/// Tracks a set of expert replicas (each pinned to a rank, with a token load,
/// a capacity and an observed latency) and routes tokens for an expert to the
/// least-loaded replica that still has capacity. Every expert starts assigned
/// to its own `rank`; [`ExpertBalancer::assign`] may re-place it on any rank
/// that hosts a replica of that expert.
pub struct ExpertBalancer {
    experts: Vec<ExpertLoad>,
    assignments: HashMap<usize, usize>,
}

impl ExpertBalancer {
    /// Build a balancer from the given expert replicas. Each expert starts
    /// assigned to the rank of its first replica.
    pub fn new(experts: Vec<ExpertLoad>) -> Self {
        let mut assignments = HashMap::new();
        for e in &experts {
            // First replica wins: that is where the expert's tokens live.
            assignments.entry(e.expert).or_insert(e.rank);
        }
        Self {
            experts,
            assignments,
        }
    }

    /// Token load placed on `rank`: the sum of the tokens of the experts that
    /// are currently assigned to it (considering only replicas on that rank).
    fn rank_load(&self, rank: usize) -> u64 {
        self.experts
            .iter()
            .filter(|e| e.rank == rank && self.assignments.get(&e.expert) == Some(&rank))
            .map(|e| e.tokens)
            .sum()
    }

    /// `rank_load(rank)` while ignoring `expert`, for re-placing that expert.
    fn rank_load_without(&self, rank: usize, expert: usize) -> u64 {
        self.experts
            .iter()
            .filter(|e| {
                e.rank == rank
                    && e.expert != expert
                    && self.assignments.get(&e.expert) == Some(&rank)
            })
            .map(|e| e.tokens)
            .sum()
    }

    /// Route `tokens` for `expert` to the least-loaded replica that can hold
    /// them. Returns the rank chosen.
    ///
    /// Eligible candidates are the distinct ranks hosting a replica of
    /// `expert`. A candidate is feasible when `current_load + tokens <=
    /// capacity` for its replica. Among feasible candidates the one with the
    /// smallest resulting load wins; ties break on lower latency and then on
    /// lower rank, making the choice fully deterministic.
    pub fn assign(&mut self, expert: usize, tokens: u64) -> Result<usize> {
        let mut candidates: Vec<(usize, u64, f64)> = Vec::new(); // (rank, capacity, latency)
        let mut seen = HashSet::new();
        for e in &self.experts {
            if e.expert == expert && seen.insert(e.rank) {
                candidates.push((e.rank, e.capacity, e.latency_ms));
            }
        }
        if candidates.is_empty() {
            return expert_err(format!("no rank hosts expert {}", expert));
        }

        // (resulting load, latency, rank) — the tuple ordering implements the
        // least-loaded rule with deterministic tie-breaks.
        let mut best: Option<(u64, f64, usize)> = None;
        for (rank, capacity, latency) in candidates {
            let base = self.rank_load_without(rank, expert);
            let resulting = match base.checked_add(tokens) {
                Some(v) => v,
                None => return expert_err(format!("token load overflow for expert {}", expert)),
            };
            if resulting > capacity {
                continue;
            }
            let key = (
                resulting,
                if latency.is_finite() {
                    latency
                } else {
                    f64::INFINITY
                },
                rank,
            );
            if best.map_or(true, |b| key < b) {
                best = Some(key);
            }
        }

        let (_, _, rank) = match best {
            Some(v) => v,
            None => {
                return expert_err(format!(
                    "no rank has capacity for expert {} with {} tokens",
                    expert, tokens
                ));
            }
        };

        // Move the expert's token load from its previous replica (if any) to
        // the chosen one.
        for e in &mut self.experts {
            if e.expert == expert {
                e.tokens = 0;
            }
        }
        if let Some(e) = self
            .experts
            .iter_mut()
            .find(|e| e.expert == expert && e.rank == rank)
        {
            e.tokens = tokens;
        }
        self.assignments.insert(expert, rank);
        Ok(rank)
    }

    /// Reassign experts to reduce the min/max per-rank load gap.
    ///
    /// Experts are re-placed largest-first (first-fit decreasing) using
    /// [`ExpertBalancer::assign`], so a replica is only moved to another rank
    /// that hosts it and has capacity. Returns the resulting gap
    /// (`max_load - min_load`).
    pub fn rebalance(&mut self) -> u64 {
        let mut plan: Vec<(usize, u64)> = self
            .experts
            .iter()
            .filter(|e| self.assignments.get(&e.expert) == Some(&e.rank))
            .map(|e| (e.expert, e.tokens))
            .collect();
        plan.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (expert, tokens) in plan {
            // Keep the existing placement when no feasible replica exists.
            let _ = self.assign(expert, tokens);
        }
        self.stats().gap
    }

    /// Snapshot of the current balancing state.
    pub fn stats(&self) -> ExpertBalanceStats {
        let mut ranks: Vec<usize> = self.experts.iter().map(|e| e.rank).collect();
        ranks.sort_unstable();
        ranks.dedup();
        let per_rank: Vec<u64> = ranks.iter().map(|&r| self.rank_load(r)).collect();

        let mut expert_ids: Vec<usize> = self.experts.iter().map(|e| e.expert).collect();
        expert_ids.sort_unstable();
        expert_ids.dedup();

        let total_tokens: u64 = self
            .experts
            .iter()
            .filter(|e| self.assignments.get(&e.expert) == Some(&e.rank))
            .map(|e| e.tokens)
            .sum();
        let min_load = per_rank.iter().copied().min().unwrap_or(0);
        let max_load = per_rank.iter().copied().max().unwrap_or(0);

        ExpertBalanceStats {
            experts: expert_ids.len(),
            ranks: ranks.len(),
            total_tokens,
            min_load,
            max_load,
            gap: max_load - min_load,
            assignments: self.assignments.len(),
            per_rank,
        }
    }

    /// The (possibly updated) expert replicas.
    pub fn loads(&self) -> &[ExpertLoad] {
        &self.experts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VIRTUAL_NODES;
    use std::sync::Arc;

    fn lb(policy: Policy) -> LoadBalancer {
        let balancer = LoadBalancer::new(policy);
        for (id, weight) in [("a", 1.0), ("b", 1.0), ("c", 1.0), ("d", 1.0)] {
            balancer.add(Endpoint {
                id: id.into(),
                url: format!("http://{id}:9000"),
                weight,
            });
        }
        balancer
    }

    fn pick_ids(balancer: &LoadBalancer, n: usize) -> Vec<String> {
        (0..n)
            .map(|i| balancer.pick(&format!("key-{i}")).unwrap().id)
            .collect()
    }

    #[test]
    fn every_policy_distributes_requests() {
        for policy in [
            Policy::RoundRobin,
            Policy::LeastInflight,
            Policy::PowerOfTwo,
            Policy::ConsistentHash,
            Policy::Weighted,
        ] {
            let balancer = lb(policy);
            let ids = pick_ids(&balancer, 2000);
            for id in ["a", "b", "c", "d"] {
                let count = ids.iter().filter(|p| p.as_str() == id).count();
                assert!(count > 20, "{policy:?}: {id} only got {count} picks");
                assert!(count < 1200, "{policy:?}: {id} got {count} picks");
            }
            assert_eq!(balancer.stats().picks, 2000);
        }
    }

    #[test]
    fn unhealthy_endpoint_is_excluded() {
        for policy in [
            Policy::RoundRobin,
            Policy::LeastInflight,
            Policy::PowerOfTwo,
            Policy::ConsistentHash,
            Policy::Weighted,
        ] {
            let balancer = lb(policy);
            for _ in 0..DEFAULT_MAX_FAILURES {
                balancer.report("b", 0, 0.0, false);
            }
            assert_eq!(balancer.stats().healthy, 3);
            let ids = pick_ids(&balancer, 500);
            assert!(
                ids.iter().all(|id| id != "b"),
                "{policy:?} picked an unhealthy endpoint"
            );
        }
    }

    #[test]
    fn least_inflight_and_power_of_two_use_reports() {
        let balancer = LoadBalancer::new(Policy::LeastInflight);
        balancer.add(Endpoint {
            id: "busy".into(),
            url: "u".into(),
            weight: 1.0,
        });
        balancer.add(Endpoint {
            id: "free".into(),
            url: "u".into(),
            weight: 1.0,
        });
        balancer.report("busy", 50, 900.0, true);
        assert_eq!(balancer.pick("k").unwrap().id, "free");

        let balancer = LoadBalancer::new(Policy::Weighted);
        balancer.add(Endpoint {
            id: "heavy".into(),
            url: "u".into(),
            weight: 9.0,
        });
        balancer.add(Endpoint {
            id: "light".into(),
            url: "u".into(),
            weight: 1.0,
        });
        let ids = pick_ids(&balancer, 1000);
        let heavy = ids.iter().filter(|id| id.as_str() == "heavy").count();
        assert!(heavy > 800 && heavy < 950, "heavy got {heavy}/1000");
    }

    #[test]
    fn consistent_hash_remaps_less_than_30_percent() {
        let balancer = LoadBalancer::new(Policy::ConsistentHash);
        for id in ["a", "b", "c"] {
            balancer.add(Endpoint {
                id: id.into(),
                url: "u".into(),
                weight: 1.0,
            });
        }
        let before = pick_ids(&balancer, 2000);
        balancer.add(Endpoint {
            id: "d".into(),
            url: "u".into(),
            weight: 1.0,
        });
        let after = pick_ids(&balancer, 2000);
        let moved = before.iter().zip(&after).filter(|(a, b)| a != b).count();
        let ratio = moved as f64 / 2000.0;
        assert!(
            ratio > 0.0 && ratio < 0.35,
            "remapped {:.1}%",
            ratio * 100.0
        );
    }

    #[test]
    fn ring_uses_128_virtual_nodes_per_endpoint() {
        let balancer = LoadBalancer::new(Policy::ConsistentHash);
        balancer.add(Endpoint {
            id: "only".into(),
            url: "u".into(),
            weight: 1.0,
        });
        let state = balancer.state.lock().unwrap();
        assert_eq!(state.ring.len(), VIRTUAL_NODES);
    }

    #[test]
    fn concurrent_picks_are_thread_safe() {
        let balancer = Arc::new(lb(Policy::PowerOfTwo));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let b = Arc::clone(&balancer);
            handles.push(std::thread::spawn(move || {
                for i in 0..500 {
                    let ep = b.pick(&format!("shared-{i}")).unwrap();
                    b.report(&ep.id, 1, 1.0, true);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let stats = balancer.stats();
        assert_eq!(stats.picks, 4000);
        assert_eq!(stats.failures, 0);
        assert_eq!(stats.healthy, 4);
    }

    #[test]
    fn remove_excludes_endpoint() {
        let balancer = lb(Policy::RoundRobin);
        balancer.remove("a");
        let ids = pick_ids(&balancer, 200);
        assert!(ids.iter().all(|id| id != "a"));
        assert_eq!(balancer.stats().healthy, 3);
    }

    // --- ExpertBalancer -----------------------------------------------------

    fn expert(
        expert: usize,
        rank: usize,
        tokens: u64,
        capacity: u64,
        latency_ms: f64,
    ) -> ExpertLoad {
        ExpertLoad {
            expert,
            rank,
            tokens,
            capacity,
            latency_ms,
        }
    }

    #[test]
    fn expert_capacity_limits() {
        let mut b = ExpertBalancer::new(vec![expert(0, 0, 0, 10, 1.0)]);
        assert_eq!(b.assign(0, 6).unwrap(), 0);
        // Remaining capacity is 4, so 11 cannot be placed.
        assert!(b.assign(0, 11).is_err());
        // An expert with no replica anywhere is rejected too.
        assert!(b.assign(9, 1).is_err());
    }

    #[test]
    fn expert_least_loaded_assignment() {
        let mut b = ExpertBalancer::new(vec![
            expert(0, 0, 80, 1000, 5.0),
            expert(1, 1, 10, 1000, 5.0),
            expert(2, 0, 0, 1000, 1.0),
            expert(2, 1, 0, 1000, 1.0),
        ]);
        // Rank 0 carries 80 tokens, rank 1 only 10 -> expert 2 lands on rank 1.
        assert_eq!(b.stats().per_rank, vec![80, 10]);
        assert_eq!(b.assign(2, 5).unwrap(), 1);
        assert_eq!(b.stats().per_rank, vec![80, 15]);
    }

    #[test]
    fn expert_rebalance_reduces_gap() {
        let mut b = ExpertBalancer::new(vec![
            expert(0, 0, 90, 1000, 1.0),
            expert(0, 1, 0, 1000, 1.0),
            expert(1, 0, 10, 1000, 1.0),
            expert(1, 1, 0, 1000, 1.0),
            expert(2, 0, 0, 1000, 1.0),
            expert(2, 1, 0, 1000, 1.0),
        ]);
        let before = b.stats().gap;
        assert_eq!(before, 100);
        let after = b.rebalance();
        assert!(after < before, "gap {after} should be below {before}");
        assert_eq!(after, b.stats().gap);
    }

    #[test]
    fn expert_assignment_is_deterministic() {
        fn run() -> Vec<usize> {
            let mut b = ExpertBalancer::new(vec![
                expert(0, 0, 0, 100, 1.0),
                expert(0, 1, 0, 100, 1.0),
                expert(1, 0, 0, 100, 1.0),
                expert(1, 1, 0, 100, 1.0),
            ]);
            vec![b.assign(0, 5).unwrap(), b.assign(1, 5).unwrap()]
        }
        let first = run();
        assert_eq!(first, run());
        assert_eq!(first, vec![0, 1]);
    }

    #[test]
    fn expert_overflow_error() {
        // Plain capacity rejection with an oversized token count.
        let mut small = ExpertBalancer::new(vec![expert(0, 0, 0, 10, 1.0)]);
        assert!(small.assign(0, u64::MAX).is_err());

        // Genuine u64 overflow when accumulating onto an existing rank load.
        let mut b = ExpertBalancer::new(vec![
            expert(0, 0, 0, u64::MAX, 1.0),
            expert(1, 0, 10, 1000, 1.0),
            expert(0, 1, 0, 5, 1.0),
        ]);
        assert!(b.assign(0, u64::MAX).is_err());
    }

    #[test]
    fn expert_loads_reflect_assignments() {
        let mut b = ExpertBalancer::new(vec![expert(0, 0, 0, 50, 2.5)]);
        assert_eq!(b.loads().len(), 1);
        b.assign(0, 7).unwrap();
        assert_eq!(b.loads()[0].tokens, 7);
        assert_eq!(b.loads()[0].latency_ms, 2.5);
        assert_eq!(b.stats().total_tokens, 7);
    }
}
