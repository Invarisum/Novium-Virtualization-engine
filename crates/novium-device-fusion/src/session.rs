//! Stateful fusion session: one virtual device with live placement counters.
//!
//! A session owns the enrolled members and the plan produced by
//! [`crate::planner::plan`]. Roles can be placed on demand and live migrations
//! between members are counted for observability.

use anyhow::Result;
use novium_virt_core::DeviceMesh;

use crate::device::{FusionMember, FusionPolicy, FusionRole, FUSED_DEVICE_ID};
use crate::planner::{plan, route_all, FusionPlan, LinkEndpoint, WeightRequest, WeightRoute};

/// Live counters for a fusion session.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionStats {
    pub members: usize,
    pub migrations: u64,
    pub placements: u64,
    pub virtual_device_id: String,
}

/// Link-aware weight routing state owned by a session.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RouterState {
    routes: Vec<WeightRoute>,
    transfers: u64,
}

/// Observable snapshot of [`RouterState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterStats {
    pub routes: usize,
    pub transfers: u64,
}

/// A running Device Fusion session backed by heterogeneous physical chips.
#[derive(Debug, Clone)]
pub struct FusionSession {
    pub members: Vec<FusionMember>,
    pub policy: FusionPolicy,
    pub plan: FusionPlan,
    pub router: RouterState,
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
            router: RouterState::default(),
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

    /// Route a batch of weight tensors over the supplied links using this
    /// session's enrolled members and policy. The decisions replace the
    /// previous routing state and are reflected in the plan description.
    pub fn route_weights(
        &mut self,
        reqs: &[WeightRequest],
        links: &[LinkEndpoint],
    ) -> Result<&[WeightRoute]> {
        let routes = route_all(reqs, &self.members, links, self.policy)?;
        self.plan.weight_routes = routes.len();
        self.router.routes = routes;
        Ok(&self.router.routes)
    }

    /// Route weights using real transport links discovered by `novium-transport`.
    pub fn route_weights_transport(
        &mut self,
        reqs: &[WeightRequest],
        links: &[novium_transport::LinkEndpoint],
    ) -> Result<&[WeightRoute]> {
        let routes = crate::planner::route_all_transport(reqs, &self.members, links, self.policy)?;
        self.plan.weight_routes = routes.len();
        self.router.routes = routes;
        Ok(&self.router.routes)
    }

    /// Record bytes moved by a routed weight fetch / stage / offload.
    pub fn note_transfer(&mut self, bytes: u64) {
        self.router.transfers = self.router.transfers.saturating_add(bytes);
        tracing::debug!(bytes, "device fusion weight transfer");
    }

    /// Snapshot of the router's counters.
    pub fn router_stats(&self) -> RouterStats {
        RouterStats {
            routes: self.router.routes.len(),
            transfers: self.router.transfers,
        }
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
