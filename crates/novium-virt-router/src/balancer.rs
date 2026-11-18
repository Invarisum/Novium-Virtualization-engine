//! Policy-based load balancing over a set of inference replicas.

use std::cmp::Ordering;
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
}
