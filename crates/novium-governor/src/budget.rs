//! Global, process-wide accounting of the finite resources the virtualization
//! engine hands out (VRAM, host RAM, SSD scratch space, KV blocks and compute
//! slots).
//!
//! A single [`ResourceBudget`] is the authoritative ledger. Components no
//! longer keep private budgets: they reserve from, and release back to, this
//! one structure. Every rejection is tagged with
//! [`novium_errors::E_MEM_OUT_OF_BUDGET`] so the serving layer can map it to a
//! structured error instead of string-matching free-form text.

use std::collections::HashMap;
use std::fmt;

use anyhow::Context as _;
use novium_errors::{code_name, ErrorCode, E_MEM_OUT_OF_BUDGET};
use serde::Serialize;

/// A finite resource tracked by the governor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum Resource {
    Vram,
    HostRam,
    Ssd,
    KvBlocks,
    ComputeSlots,
}

impl Resource {
    /// Stable lowercase name, handy for logs and metrics.
    pub fn as_str(self) -> &'static str {
        match self {
            Resource::Vram => "vram",
            Resource::HostRam => "host_ram",
            Resource::Ssd => "ssd",
            Resource::KvBlocks => "kv_blocks",
            Resource::ComputeSlots => "compute_slots",
        }
    }
}

impl fmt::Display for Resource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The error carried inside an `anyhow::Error` when a reservation would blow
/// a limit. It owns the [`ErrorCode`] so callers can downcast and branch on the
/// machine-readable code, and its `Display` text mentions the symbolic code
/// name so it is useful in logs too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetError {
    pub code: ErrorCode,
    pub resource: Resource,
    pub requested: u64,
    pub limit: u64,
    pub used: u64,
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): cannot reserve {} more {} (used {}, limit {})",
            code_name(self.code),
            self.code.0,
            self.requested,
            self.resource,
            self.used,
            self.limit
        )
    }
}

impl std::error::Error for BudgetError {}

/// Point-in-time view of a [`ResourceBudget`].
#[derive(Debug, Clone, Serialize)]
pub struct BudgetSnapshot {
    pub limits: HashMap<Resource, u64>,
    pub used: HashMap<Resource, u64>,
    pub free: HashMap<Resource, u64>,
}

/// The single global ledger. Cloning produces a detached copy; share it via
/// `Arc<Mutex<_>>` (the [`Governor`](crate::Governor) does this for you).
#[derive(Debug, Clone)]
pub struct ResourceBudget {
    pub limits: HashMap<Resource, u64>,
    pub used: HashMap<Resource, u64>,
}

impl ResourceBudget {
    /// Build a budget where every resource starts fully unused. Resources not
    /// present in `limits` are treated as having a zero limit.
    pub fn new(limits: HashMap<Resource, u64>) -> Self {
        let used = limits.keys().copied().map(|r| (r, 0)).collect();
        Self { limits, used }
    }

    /// Atomically reserve `amount` of `resource`.
    ///
    /// On success the used counter is increased. On failure nothing changes and
    /// the returned error carries [`E_MEM_OUT_OF_BUDGET`] both as a downcastable
    /// [`BudgetError`] and in its display text.
    pub fn try_reserve(&mut self, resource: Resource, amount: u64) -> anyhow::Result<()> {
        let limit = self.limits.get(&resource).copied().unwrap_or(0);
        let used = self.used.entry(resource).or_insert(0);
        let next = used.saturating_add(amount);
        if next > limit {
            let err = BudgetError {
                code: E_MEM_OUT_OF_BUDGET,
                resource,
                requested: amount,
                limit,
                used: *used,
            };
            return Err(Err::<(), BudgetError>(err)
                .context(format!(
                    "{} ({}): global budget reservation rejected",
                    code_name(E_MEM_OUT_OF_BUDGET),
                    E_MEM_OUT_OF_BUDGET.0
                ))
                .unwrap_err());
        }
        *used = next;
        Ok(())
    }

    /// Return a previously reserved `amount` to the pool. Underflows saturate
    /// at zero so a buggy caller cannot wrap the ledger.
    pub fn release(&mut self, resource: Resource, amount: u64) {
        let used = self.used.entry(resource).or_insert(0);
        *used = used.saturating_sub(amount);
    }

    /// Currently reserved units of `resource`.
    pub fn used(&self, resource: Resource) -> u64 {
        self.used.get(&resource).copied().unwrap_or(0)
    }

    /// Remaining units of `resource`.
    pub fn free(&self, resource: Resource) -> u64 {
        let limit = self.limits.get(&resource).copied().unwrap_or(0);
        limit.saturating_sub(self.used(resource))
    }

    /// Fraction of `resource` currently consumed (`0.0` for a zero limit).
    pub fn utilization(&self, resource: Resource) -> f64 {
        let limit = self.limits.get(&resource).copied().unwrap_or(0);
        if limit == 0 {
            return 0.0;
        }
        self.used(resource) as f64 / limit as f64
    }

    /// True when *any* tracked resource exceeds `fraction` of its limit.
    pub fn over_threshold(&self, fraction: f64) -> bool {
        self.limits.keys().any(|r| self.utilization(*r) > fraction)
    }

    /// Copy the current counters (including an explicit `free` map) for
    /// telemetry without exposing interior mutability.
    pub fn snapshot(&self) -> BudgetSnapshot {
        let limits = self.limits.clone();
        let used = self
            .limits
            .keys()
            .map(|r| (*r, self.used(*r)))
            .collect::<HashMap<_, _>>();
        let free = self
            .limits
            .keys()
            .map(|r| (*r, self.free(*r)))
            .collect::<HashMap<_, _>>();
        BudgetSnapshot { limits, used, free }
    }
}

impl From<HashMap<Resource, u64>> for ResourceBudget {
    fn from(limits: HashMap<Resource, u64>) -> Self {
        Self::new(limits)
    }
}
