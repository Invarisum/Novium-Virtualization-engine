//! Costed placement planner: phases become sharded device nodes connected by
//! sequential / migration edges.

use std::cmp::Ordering;

use anyhow::{bail, Result};
use novium_virt_core::{DeviceMesh, SysfsThermalSource, ThermalPolicy, SHARED_SYSTEM_RAM_MB};

use crate::ir::{PhaseDecl, PlacementPolicy, WorkloadDecl};

/// Fixed synchronisation / merge overhead charged to each shard (ms).
const SHARD_OVERHEAD_MS: f64 = 0.25;
/// A split must be at least this much faster than the single-device plan.
const SHARD_MIN_GAIN: f64 = 0.90;
/// Rough watts attributed to one active shard when enforcing a power budget.
const ESTIMATED_SHARD_POWER_W: f64 = 150.0;

/// One scheduled piece of a phase. Several nodes may share a `phase` name
/// when the phase was split into shards.
#[derive(Debug, Clone)]
pub struct SliceNode {
    pub id: usize,
    pub phase: String,
    pub device_id: String,
    pub device_index: usize,
    pub expect_ms: f64,
    pub shard: usize,
    /// Set to the predecessor node id when state migrates across devices.
    pub migrate_from: Option<usize>,
}

/// Execution DAG produced by [`compile`]. Node ids are dense and edges always
/// point from an earlier phase to a later phase.
#[derive(Debug, Clone, Default)]
pub struct SliceDag {
    pub nodes: Vec<SliceNode>,
    pub edges: Vec<(usize, usize)>,
}

impl SliceDag {
    /// Longest path through the DAG, i.e. the wall-clock time of the plan.
    ///
    /// Edges currently encode sequential phase boundaries, so this reduces to
    /// the sum of the per-phase critical shards for a linear plan. The
    /// implementation is a generic longest-path computation so it also handles
    /// the fan-in/fan-out edges emitted between sharded phases.
    pub fn total_ms(&self) -> f64 {
        let n = self.nodes.len();
        if n == 0 {
            return 0.0;
        }

        let mut successors = vec![Vec::new(); n];
        let mut remaining = vec![0usize; n];
        for &(from, to) in &self.edges {
            if from < n && to < n {
                successors[from].push(to);
                remaining[to] += 1;
            }
        }

        let mut earliest_start = vec![0.0f64; n];
        let mut finish = vec![0.0f64; n];
        let mut queue: Vec<usize> = (0..n).filter(|&i| remaining[i] == 0).collect();

        while let Some(node) = queue.pop() {
            let done = earliest_start[node] + self.nodes[node].expect_ms.max(0.0);
            finish[node] = done;
            for &next in &successors[node] {
                earliest_start[next] = earliest_start[next].max(done);
                remaining[next] -= 1;
                if remaining[next] == 0 {
                    queue.push(next);
                }
            }
        }

        // Defensive: cycles should never be emitted by `compile`, but never
        // panic or under-report if a caller hands us one.
        for i in 0..n {
            if remaining[i] > 0 {
                finish[i] = earliest_start[i] + self.nodes[i].expect_ms.max(0.0);
            }
        }

        finish.into_iter().fold(0.0f64, f64::max)
    }
}

/// Compile a workload into a costed DAG on the given heterogeneous mesh.
pub fn compile(
    workload: &WorkloadDecl,
    mesh: &DeviceMesh,
    policy: &PlacementPolicy,
) -> Result<SliceDag> {
    if mesh.devices.is_empty() {
        bail!("cannot compile onto an empty device mesh");
    }

    let mut dag = SliceDag::default();
    let mut previous_nodes: Vec<usize> = Vec::new();
    let mut previous_device: Option<(usize, String)> = None;
    let max_shards = effective_max_shards(policy);
    let thermal_policy = ThermalPolicy {
        throttle_temp_c: 80.0,
        max_power_w: if policy.power_budget_w.is_finite() && policy.power_budget_w > 0.0 {
            policy.power_budget_w as f32
        } else {
            f32::MAX
        },
    };

    for phase in &workload.phases {
        let flops = phase.flops.max(0.0);
        let candidates = candidate_indices(mesh, phase, policy);
        if candidates.is_empty() {
            bail!("no eligible device for phase '{}'", phase.name);
        }

        // 1. Affinity-aware choice using the core cost model.
        let chosen = select_device(
            mesh,
            &candidates,
            flops,
            phase.bytes,
            phase.affinity_enum(),
            policy,
            &thermal_policy,
        );
        let mut base_cost = mesh.devices[chosen].cost_ms(flops, phase.bytes);

        // 2. Deadline override: fall back to the fastest *actual* device when
        //    the affinity-flavoured pick would miss the phase deadline.
        let deadline = phase
            .deadline_ms
            .filter(|d| d.is_finite() && *d > 0.0);
        let deadline_missed = match deadline {
            Some(limit) if base_cost > limit => true,
            _ => false,
        };
        let mut primary = chosen;
        if deadline_missed {
            let fastest = candidates
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    mesh.devices[a]
                        .cost_ms(flops, phase.bytes)
                        .partial_cmp(&mesh.devices[b].cost_ms(flops, phase.bytes))
                        .unwrap_or(Ordering::Equal)
                })
                .unwrap_or(chosen);
            primary = fastest;
            base_cost = mesh.devices[fastest].cost_ms(flops, phase.bytes);
        }

        // 3. Optional shard split across distinct devices.
        let threshold = if deadline_missed { 1.0 } else { SHARD_MIN_GAIN };
        let mut placement = if phase.splittable && max_shards > 1 {
            plan_shards(
                mesh,
                &candidates,
                phase,
                flops,
                max_shards,
                base_cost,
                threshold,
            )
        } else {
            None
        };

        if let Some(ref mut shards) = placement {
            // Keep the primary device as shard 0 for a stable, readable plan.
            if let Some(pos) = shards.iter().position(|(idx, _)| *idx == primary) {
                let first = shards.remove(pos);
                shards.insert(0, first);
            }
        }

        let placement = placement
            .unwrap_or_else(|| vec![(primary, base_cost)]);

        // 4. Materialise nodes and wire them to the preceding phase.
        let mut current_nodes: Vec<usize> = Vec::new();
        let mut current_device: Option<(usize, String)> = None;
        for (shard_index, &(device_index, expect_ms)) in placement.iter().enumerate() {
            let device = &mesh.devices[device_index];
            let migrate_from = match &previous_device {
                Some((prev_id, prev_device_id)) if prev_device_id != &device.id => Some(*prev_id),
                _ => None,
            };

            let node = SliceNode {
                id: dag.nodes.len(),
                phase: phase.name.clone(),
                device_id: device.id.clone(),
                device_index,
                expect_ms,
                shard: shard_index,
                migrate_from,
            };
            let node_id = node.id;

            for &predecessor in &previous_nodes {
                dag.edges.push((predecessor, node_id));
            }
            dag.nodes.push(node);

            if current_device.is_none() {
                current_device = Some((node_id, device.id.clone()));
            }
            current_nodes.push(node_id);
        }

        previous_nodes = current_nodes;
        previous_device = current_device;
    }

    Ok(dag)
}

/// Candidate device indices after architecture / shared-memory filters.
fn candidate_indices(
    mesh: &DeviceMesh,
    phase: &PhaseDecl,
    policy: &PlacementPolicy,
) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..mesh.devices.len()).collect();

    if let Some(arch) = phase.arch_filter() {
        let matching: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| mesh.devices[i].arch == arch)
            .collect();
        if !matching.is_empty() {
            indices = matching;
        }
    }

    if policy.prefer_shared_memory {
        let shared: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| {
                mesh.devices[i].is_integrated()
                    || mesh.devices[i].vram_mb == SHARED_SYSTEM_RAM_MB
            })
            .collect();
        if !shared.is_empty() {
            indices = shared;
        }
    }

    indices
}

/// Choose a device with the core cost model, optionally thermal-aware.
fn select_device(
    mesh: &DeviceMesh,
    candidates: &[usize],
    flops: f64,
    bytes: u64,
    affinity: novium_virt_core::Affinity,
    policy: &PlacementPolicy,
    thermal: &ThermalPolicy,
) -> usize {
    let sub_mesh = DeviceMesh::new(
        candidates
            .iter()
            .map(|&i| mesh.devices[i].clone())
            .collect(),
    );

    if policy.thermal_aware {
        if let Some(local) =
            sub_mesh.best_for_thermal(flops, bytes, affinity, &SysfsThermalSource, thermal)
        {
            return candidates[local];
        }
    }
    sub_mesh
        .best_for(flops, bytes, affinity)
        .map(|local| candidates[local])
        .unwrap_or(candidates[0])
}

/// Cap shards by both the explicit policy limit and the power budget.
fn effective_max_shards(policy: &PlacementPolicy) -> usize {
    if policy.max_shards <= 1 {
        return 1;
    }
    let power_cap = if policy.power_budget_w.is_finite() && policy.power_budget_w > 0.0 {
        (policy.power_budget_w / ESTIMATED_SHARD_POWER_W)
            .floor()
            .max(1.0) as usize
    } else {
        usize::MAX
    };
    policy.max_shards.min(power_cap)
}

/// Find the shard count (2..=max_shards) that actually beats the single-device
/// estimate. Each shard runs on a distinct device, ranked by core cost for its
/// slice of the work; the phase duration is the slowest shard plus overhead.
fn plan_shards(
    mesh: &DeviceMesh,
    candidates: &[usize],
    phase: &PhaseDecl,
    flops: f64,
    max_shards: usize,
    base_cost_ms: f64,
    threshold: f64,
) -> Option<Vec<(usize, f64)>> {
    let k_max = max_shards.min(candidates.len());
    if k_max < 2 {
        return None;
    }

    let mut best: Option<(f64, Vec<(usize, f64)>)> = None;
    for k in 2..=k_max {
        let shard_flops = flops / k as f64;
        let shard_bytes = ((phase.bytes as f64) / k as f64).round().max(0.0) as u64;
        let mut ranked: Vec<(usize, f64)> = candidates
            .iter()
            .map(|&i| {
                let ms = mesh.devices[i].cost_ms(shard_flops, shard_bytes) + SHARD_OVERHEAD_MS;
                (i, ms)
            })
            .collect();
        ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        ranked.truncate(k);

        let worst = ranked.iter().map(|(_, ms)| *ms).fold(0.0f64, f64::max);
        if worst < base_cost_ms * threshold
            && best.as_ref().map_or(true, |(current, _)| worst < *current)
        {
            best = Some((worst, ranked));
        }
    }

    best.map(|(_, plan)| plan)
}
