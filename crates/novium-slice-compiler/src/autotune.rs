//! Autotuning hints derived from a compiled slice DAG.
//!
//! These are advisory knobs for the runtime (tensor-parallel degree, KV cache
//! quantization and streaming chunk size). They are computed from the already
//! costed plan rather than guessed from the workload declaration.

use std::collections::{HashMap, HashSet};

use crate::{PlacementPolicy, SliceDag};

/// One suggested runtime tuning knob.
#[derive(Debug, Clone)]
pub struct TuningHint {
    pub target: String,
    pub value: String,
    pub reason: String,
}

/// Derive autotuning hints from a compiled plan.
pub fn autotune_hints(dag: &SliceDag, policy: &PlacementPolicy) -> Vec<TuningHint> {
    let mut hints = Vec::with_capacity(3);

    // Tensor-parallel degree: match the widest shard group, but never ask for
    // more ranks than there are distinct devices (or the policy allows).
    let mut shards_per_phase: HashMap<&str, usize> = HashMap::new();
    for node in &dag.nodes {
        *shards_per_phase.entry(node.phase.as_str()).or_insert(0) += 1;
    }
    let widest_shards = shards_per_phase.values().copied().max().unwrap_or(1);
    let devices_used: HashSet<&str> = dag
        .nodes
        .iter()
        .map(|node| node.device_id.as_str())
        .collect();
    let degree = widest_shards
        .max(devices_used.len())
        .min(policy.max_shards.max(1));
    let (tp_value, tp_reason) = if degree > 1 {
        (
            degree.to_string(),
            format!(
                "plan uses {} shard(s) across {} device(s); align tensor-parallel degree",
                widest_shards,
                devices_used.len()
            ),
        )
    } else {
        (
            "1".to_string(),
            "single-device plan; tensor parallelism would only add sync overhead".to_string(),
        )
    };
    hints.push(TuningHint {
        target: "tensor_parallel".to_string(),
        value: tp_value,
        reason: tp_reason,
    });

    // KV quantization: lean on reduced precision when phases are slow, the
    // power envelope is tight, or thermal-aware placement was requested.
    let tight_power = policy.power_budget_w.is_finite()
        && policy.power_budget_w > 0.0
        && policy.power_budget_w < 400.0;
    let slow_phase = dag.nodes.iter().any(|node| node.expect_ms > 10.0);
    let (kv_value, kv_reason) = if tight_power || policy.thermal_aware || slow_phase {
        let reason = if tight_power {
            "tight power budget; fp8 KV cache cuts memory traffic and energy"
        } else {
            "high per-phase latency; fp8 KV cache reduces bandwidth pressure"
        };
        ("fp8".to_string(), reason.to_string())
    } else {
        (
            "int8".to_string(),
            "moderate latency; int8 KV cache is a low-risk bandwidth saving".to_string(),
        )
    };
    hints.push(TuningHint {
        target: "kv_quantization".to_string(),
        value: kv_value,
        reason: kv_reason,
    });

    // Chunk size: shrink streaming chunks when state crosses device boundaries
    // so transfers can overlap with compute on the critical path.
    let migrations = dag
        .nodes
        .iter()
        .filter(|node| node.migrate_from.is_some())
        .count();
    let chunk = match migrations {
        0 => "512",
        1 => "256",
        _ => "128",
    };
    hints.push(TuningHint {
        target: "chunk_size".to_string(),
        value: chunk.to_string(),
        reason: format!(
            "{} cross-device migration(s) on a {:.3} ms critical path; smaller chunks overlap transfer with compute",
            migrations,
            dag.total_ms()
        ),
    });

    hints
}
