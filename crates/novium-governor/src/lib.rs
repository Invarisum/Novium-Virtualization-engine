//! One global resource governor for the Novium virtualization engine.
//!
//! Historically each component owned an independent budget, which made it
//! impossible to reason about total VRAM/RAM/SSD/swap pressure. This crate
//! centralises the decision: [`Governor`] serialises reservation, fair-share
//! admission, backpressure signalling and preemption accounting through a
//! single API.

pub mod budget;
pub mod fairshare;

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde::Serialize;

pub use budget::{BudgetError, BudgetSnapshot, Resource, ResourceBudget};
pub use fairshare::{FairShare, FairShareSnapshot, TenantUsage};

/// Utilisation above which the global backpressure flag is raised.
pub const BACKPRESSURE_THRESHOLD: f64 = 0.9;

/// Everything a caller may want for metrics or admission decisions.
#[derive(Debug, Clone, Serialize)]
pub struct GovernorStats {
    pub backpressured: bool,
    pub preemptions: u64,
    pub admitted: usize,
    pub budget: BudgetSnapshot,
    pub fair_share: FairShareSnapshot,
}

/// The process-wide governor. Cheap to clone: all clones share the same ledger,
/// fair-share table and atomics.
pub struct Governor {
    budget: Arc<Mutex<ResourceBudget>>,
    fair: Arc<Mutex<FairShare>>,
    backpressure: AtomicBool,
    preemptions: AtomicU64,
}

impl Governor {
    /// Create a governor from a budget (or anything convertible to one, such
    /// as a `HashMap<Resource, u64>`).
    pub fn new(budget: impl Into<ResourceBudget>) -> Self {
        Self {
            budget: Arc::new(Mutex::new(budget.into())),
            fair: Arc::new(Mutex::new(FairShare::new())),
            backpressure: AtomicBool::new(false),
            preemptions: AtomicU64::new(0),
        }
    }

    /// Attempt to reserve `needs` for `tenant` and admit it within `capacity`.
    ///
    /// The global budget is checked first and every resource is reserved
    /// together; if any single reservation fails, already-reserved units are
    /// released defensively before returning the error. Fair-share is consulted
    /// next and its failure likewise unwinds all reservations. A rejected
    /// tenant for which a victim exists increments the preemption counter.
    pub fn try_admit(
        &self,
        tenant: &str,
        needs: &[(Resource, u64)],
        capacity: usize,
    ) -> Result<()> {
        // Phase 1: reserve the whole request from the single global ledger.
        {
            let mut budget = self.budget.lock().unwrap();
            let mut reserved: Vec<(Resource, u64)> = Vec::with_capacity(needs.len());
            for &(resource, amount) in needs {
                match budget.try_reserve(resource, amount) {
                    Ok(()) => reserved.push((resource, amount)),
                    Err(err) => {
                        for &(r, a) in reserved.iter().rev() {
                            budget.release(r, a);
                        }
                        self.refresh_backpressure(&budget);
                        return Err(err);
                    }
                }
            }
            self.refresh_backpressure(&budget);
        }

        // Phase 2: fair-share admission.
        let admitted = {
            let mut fair = self.fair.lock().unwrap();
            fair.admit(tenant, capacity)
        };
        if !admitted {
            {
                let mut budget = self.budget.lock().unwrap();
                for &(resource, amount) in needs {
                    budget.release(resource, amount);
                }
                self.refresh_backpressure(&budget);
            }
            // SLA-aware preemption: identify the cheapest victim to shed, but
            // do not silently admit the newcomer -- the caller decides whether
            // to retry after the victim has been drained.
            let victim = self.fair.lock().unwrap().victim();
            if let Some(ref v) = victim {
                self.preemptions.fetch_add(1, Ordering::SeqCst);
                tracing::info!(tenant = %tenant, victim = %v, "governor selected preemption victim");
            }
            anyhow::bail!(
                "tenant '{}' rejected by fair-share admission{}",
                tenant,
                victim
                    .map(|v| format!(" (preemption candidate: {})", v))
                    .unwrap_or_default()
            );
        }

        // Phase 3: the tenant is now active.
        {
            let mut fair = self.fair.lock().unwrap();
            fair.record(tenant, 0);
        }
        Ok(())
    }

    /// Return resources and record completed work for `tenant`.
    pub fn complete(&self, tenant: &str, resources: &[(Resource, u64)], tokens: u64) {
        {
            let mut budget = self.budget.lock().unwrap();
            for &(resource, amount) in resources {
                budget.release(resource, amount);
            }
            self.refresh_backpressure(&budget);
        }
        let mut fair = self.fair.lock().unwrap();
        fair.record(tenant, tokens);
    }

    /// Manually override the backpressure flag (e.g. from an external health
    /// signal). Budget operations refresh it from live utilisation afterwards.
    pub fn set_backpressure(&self, value: bool) {
        self.backpressure.store(value, Ordering::SeqCst);
    }

    /// Current backpressure state.
    pub fn is_backpressured(&self) -> bool {
        self.backpressure.load(Ordering::SeqCst)
    }

    /// Number of times a rejected admission selected a preemption victim.
    pub fn preemptions(&self) -> u64 {
        self.preemptions.load(Ordering::SeqCst)
    }

    /// Consistent snapshot of budget, fair-share, backpressure and preemption
    /// counters. The two mutexes are never held simultaneously.
    pub fn stats(&self) -> GovernorStats {
        let budget = self.budget.lock().unwrap().snapshot();
        let (fair_share, admitted) = {
            let fair = self.fair.lock().unwrap();
            let snapshot = fair.snapshot();
            let admitted = snapshot.tenants.iter().filter(|t| t.requests > 0).count();
            (snapshot, admitted)
        };
        GovernorStats {
            backpressured: self.is_backpressured(),
            preemptions: self.preemptions(),
            admitted,
            budget,
            fair_share,
        }
    }

    /// Keep the backpressure flag in sync with real global utilisation.
    fn refresh_backpressure(&self, budget: &ResourceBudget) {
        self.backpressure.store(
            budget.over_threshold(BACKPRESSURE_THRESHOLD),
            Ordering::SeqCst,
        );
    }
}

impl Clone for Governor {
    fn clone(&self) -> Self {
        Self {
            budget: Arc::clone(&self.budget),
            fair: Arc::clone(&self.fair),
            backpressure: AtomicBool::new(self.is_backpressured()),
            preemptions: AtomicU64::new(self.preemptions()),
        }
    }
}
