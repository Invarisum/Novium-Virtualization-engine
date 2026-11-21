//! Per-tenant fair-share accounting and SLA-aware victim selection.
//!
//! Weights are deliberately cheap to compute: a tenant's priority divided by
//! its (token + request) usage. Heavy, low-priority tenants therefore sink to
//! the bottom of the ranking and are the first candidates for preemption.
//! Deadline-bearing tenants are protected: [`FairShare::victim`] always prefers
//! a tenant with no deadline when one exists.

use std::cmp::Ordering;
use std::collections::HashMap;

use serde::Serialize;

/// Running usage record for one tenant.
#[derive(Debug, Clone, Serialize)]
pub struct TenantUsage {
    pub tenant: String,
    pub tokens: u64,
    pub requests: u64,
    pub priority: u8,
    pub deadline_ms: Option<u64>,
}

/// Immutable view of the fair-share table.
#[derive(Debug, Clone, Serialize)]
pub struct FairShareSnapshot {
    /// Sorted by tenant name for stable comparison in tests and telemetry.
    pub tenants: Vec<TenantUsage>,
    pub victim: Option<String>,
}

/// Pure bookkeeping; no clocks, no I/O, fully deterministic.
#[derive(Debug, Clone, Default)]
pub struct FairShare {
    tenants: HashMap<String, TenantUsage>,
}

impl FairShare {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a full tenant record. Useful for configuring
    /// `priority`/`deadline_ms` before requests start arriving.
    pub fn insert(&mut self, usage: TenantUsage) {
        self.tenants.insert(usage.tenant.clone(), usage);
    }

    /// Record that a tenant produced `tokens` more tokens and issued one more
    /// request. New tenants start at priority 1 with no deadline.
    pub fn record(&mut self, tenant: impl AsRef<str>, tokens: u64) {
        let key = tenant.as_ref().to_owned();
        let entry = self.tenants.entry(key).or_insert_with(|| TenantUsage {
            tenant: tenant.as_ref().to_owned(),
            tokens: 0,
            requests: 0,
            priority: 1,
            deadline_ms: None,
        });
        entry.tokens = entry.tokens.saturating_add(tokens);
        entry.requests = entry.requests.saturating_add(1);
    }

    /// Change a tenant's priority (higher = more favoured). Unknown tenants
    /// are created lazily.
    pub fn set_priority(&mut self, tenant: impl AsRef<str>, priority: u8) {
        let key = tenant.as_ref().to_owned();
        let entry = self.tenants.entry(key).or_insert_with(|| TenantUsage {
            tenant: tenant.as_ref().to_owned(),
            tokens: 0,
            requests: 0,
            priority,
            deadline_ms: None,
        });
        entry.priority = priority;
    }

    /// Attach or clear a tenant's SLA deadline. Tenants with a deadline are
    /// protected from preemption whenever a deadline-free alternative exists.
    pub fn set_deadline(&mut self, tenant: impl AsRef<str>, deadline_ms: Option<u64>) {
        let key = tenant.as_ref().to_owned();
        let entry = self.tenants.entry(key).or_insert_with(|| TenantUsage {
            tenant: tenant.as_ref().to_owned(),
            tokens: 0,
            requests: 0,
            priority: 1,
            deadline_ms,
        });
        entry.deadline_ms = deadline_ms;
    }

    /// Weight of a tenant: `priority / (tokens + requests + 1)`.
    ///
    /// The `+1` keeps brand-new tenants finite and avoids division by zero.
    /// A higher score means the tenant has a stronger claim on capacity.
    /// Unknown tenants score `0.0`.
    pub fn weight(&self, tenant: impl AsRef<str>) -> f64 {
        let key = tenant.as_ref();
        match self.tenants.get(key) {
            Some(u) => {
                let usage = u.tokens.saturating_add(u.requests).saturating_add(1) as f64;
                (u.priority.max(1) as f64) / usage
            }
            None => 0.0,
        }
    }

    /// Decide whether `tenant` fits within `capacity` active tenants.
    ///
    /// Active tenants are those with at least one recorded request. When the
    /// table is over capacity we keep the `capacity` highest-weight tenants;
    /// ties break by tenant name so the result is deterministic.
    pub fn admit(&mut self, tenant: impl AsRef<str>, capacity: usize) -> bool {
        if capacity == 0 {
            return false;
        }
        let key = tenant.as_ref();
        let mut ranked: Vec<(f64, String)> = self
            .tenants
            .iter()
            .filter(|(_, u)| u.requests > 0)
            .map(|(t, _)| (self.weight(t), t.clone()))
            .collect();
        if !ranked.iter().any(|(_, t)| t == key) {
            ranked.push((self.weight(key), key.to_owned()));
        }
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        ranked
            .iter()
            .position(|(_, t)| t == key)
            .map(|pos| pos < capacity)
            .unwrap_or(false)
    }

    /// Lowest-weight active tenant, preferring one without a deadline.
    ///
    /// This is the SLA-aware preemption candidate: shedding a tenant that has
    /// no deadline avoids breaking an explicit latency promise. Ties break by
    /// tenant name. Returns `None` when no tenant has issued a request yet.
    pub fn victim(&self) -> Option<String> {
        let active = self.tenants.iter().filter(|(_, u)| u.requests > 0);
        let candidates: Vec<_> = active.collect();
        let pool = if candidates.is_empty() {
            self.tenants.iter().collect::<Vec<_>>()
        } else {
            candidates
        };
        pool.into_iter()
            .min_by(|(ka, ua), (kb, ub)| {
                // `false` (no deadline) sorts before `true` (has deadline).
                ua.deadline_ms
                    .is_some()
                    .cmp(&ub.deadline_ms.is_some())
                    .then_with(|| {
                        self.weight(ka)
                            .partial_cmp(&self.weight(kb))
                            .unwrap_or(Ordering::Equal)
                    })
                    .then_with(|| ka.cmp(kb))
            })
            .map(|(k, _)| k.clone())
    }

    /// Snapshot of all tenants (name-sorted) plus the current victim choice.
    pub fn snapshot(&self) -> FairShareSnapshot {
        let mut tenants: Vec<TenantUsage> = self.tenants.values().cloned().collect();
        tenants.sort_by(|a, b| a.tenant.cmp(&b.tenant));
        FairShareSnapshot {
            tenants,
            victim: self.victim(),
        }
    }
}
