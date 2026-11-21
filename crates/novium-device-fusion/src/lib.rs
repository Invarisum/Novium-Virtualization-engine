//! # Device Fusion
//!
//! **Device Fusion** presents multiple heterogeneous chips — CPU, iGPU, dGPU,
//! NPU, ASIC, MCU — as *one* virtual device with a single memory and
//! enrollment model. Applications bind to [`FUSED_DEVICE_ID`] and the fusion
//! planner decides which physical member runs each logical role (prefill,
//! decode, attention, expert, offload, control) under a policy.
//!
//! This is deliberately distinct from **tensor parallelism**. Tensor
//! parallelism is a single mechanism: splitting one operator's tensors across
//! identical workers to fit memory or increase throughput. Device Fusion is
//! the wider abstraction; tensor parallelism is just one tool it may use when
//! no single member can hold the working set. Fusion also covers:
//!
//! * **Unified memory** — one enrollment/enumeration model across all chips,
//!   including shared-RAM iGPUs and host CPUs.
//! * **Role-based placement** — compute-bound prefill goes to a GPU,
//!   latency-bound decode to a low-latency iGPU/NPU, overflow to CPU RAM.
//! * **Live migration** — sessions count role migrations between members as
//!   thermal/load conditions change, without changing the virtual device id.
//!
//! ```
//! use novium_device_fusion::{FusionMember, FusionPolicy, FusionRole, FusionSession};
//! // let session = FusionSession::new(members, FusionPolicy::Balanced, 128, kv_bytes)?;
//! let _ = (FusionRole::Prefill, FusionPolicy::default());
//! ```

pub mod device;
pub mod planner;
pub mod session;

#[cfg(test)]
mod tests;

pub use device::{FusionMember, FusionPolicy, FusionRole, FUSED_DEVICE_ID};
pub use planner::{
    plan, route_all, route_all_transport, route_weight, route_weight_transport, FusionPlan,
    LinkEndpoint, LinkKind, LinkProfile, Placement, RouteAction, WeightRequest, WeightRoute,
};
pub use session::{fused_from_mesh, FusionSession, FusionStats, RouterState, RouterStats};
