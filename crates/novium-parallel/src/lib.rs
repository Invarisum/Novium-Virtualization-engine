//! Unified parallelism planning for the Novium virtualization engine.
//!
//! Large serving stacks combine five orthogonal parallelism strategies:
//!
//! * **TP** — tensor (intra-layer matrix) parallelism
//! * **PP** — pipeline (inter-layer stage) parallelism
//! * **DP** — data (replica) parallelism for throughput
//! * **EP** — expert (Mixture-of-Experts) parallelism
//! * **CP** — context (long sequence) parallelism
//!
//! [`planner::plan`] turns a workload description ([`ParallelRequest`]) and a
//! cluster shape (`world_size`, `memory_per_rank`) into a deterministic
//! [`ParallelPlan`]. The resulting [`ParallelGroup`]s are process-group
//! descriptions intended to map conceptually onto the cluster collectives
//! exposed elsewhere in the engine. No communication is performed here — this
//! crate is pure planning and topology bookkeeping.

pub mod mode;
pub mod planner;

#[cfg(test)]
mod tests;

pub use mode::{ParallelGroup, ParallelMode, ParallelTopology};
pub use planner::{plan, ParallelPlan, ParallelRequest};
