//! Stateful fusion session: one virtual device with live placement counters.
//!
//! A session owns the enrolled members and the plan produced by
//! [`crate::planner::plan`]. Roles can be placed on demand and live migrations
//! between members are counted for observability.

use anyhow::Result;
use novium_virt_core::DeviceMesh;

use crate::device::{FusionMember, FusionPolicy, FusionRole, FUSED_DEVICE_ID};
use crate::planner::{plan, FusionPlan};

/// Live counters for a fusion session.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionStats {
    pub members: usize,
    pub migrations: u64,
    pub placements: u64,
    pub virtual_device_id: String,
}

/// A running Device Fusion session backed by heterogeneous physical chips.
#[derive(Debug, Clone)]
pub struct FusionSession {
    pub members: Vec<FusionMember>,
    pub policy: FusionPolicy,
    pub plan: FusionPlan,
    migrations: u64,
    placements: u64,
}

impl FusionSession {
    /// Enroll `members` and build a plan for `tokens` tokens / `kv_bytes` KV cache.
    pub fn new(
        members: Vec<FusionMember>,
        policy: FusionPolicy,
        tokens: usize,
        kv_bytes: u64,
    ) -> Result<Self> {
        let plan = plan(&members, policy, tokens, kv_bytes)?;
        Ok(Self {
            members,
            policy,
            plan,
            migrations: 0,
            placements: 0,
        })
    }

    /// Place one role, returning the chosen physical member id.
    ///
    /// Every successful placement increments the session's placement counter.
    pub fn place(&mut self, role: FusionRole) -> Option<String> {
        let member_id = self
            .plan
            .placements
            .iter()
            .find(|p| p.role == role)
            .map(|p| p.member_id.clone());
        if member_id.is_some() {
            self.placements += 1;
        }
        member_id
    }

    /// Record a live migration of a role from one member to another.
    pub fn note_migration(&mut self, from: &str, to: &str) {
        self.migrations += 1;
        tracing::debug!(from, to, "device fusion live migration");
    }

    /// Snapshot of the session's counters.
    pub fn stats(&self) -> FusionStats {
        FusionStats {
            members: self.members.len(),
            migrations: self.migrations,
            placements: self.placements,
            virtual_device_id: Self::virtual_device_id().to_string(),
        }
    }

    /// Enrolled physical members.
    pub fn members(&self) -> &[FusionMember] {
        &self.members
    }

    /// Stable id of the single virtual device exposed by fusion.
    pub fn virtual_device_id() -> &'static str {
        FUSED_DEVICE_ID
    }
}

/// Convenience constructor that maps a [`DeviceMesh`] into fusion members.
pub fn fused_from_mesh(
    mesh: &DeviceMesh,
    policy: FusionPolicy,
    tokens: usize,
    kv_bytes: u64,
) -> Result<FusionSession> {
    let members = mesh.devices.iter().map(FusionMember::from_device).collect();
    FusionSession::new(members, policy, tokens, kv_bytes)
}
