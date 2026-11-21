//! Deterministic planning of the five parallelism strategies.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::mode::{ParallelGroup, ParallelMode};

/// Description of a workload to be parallelized.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelRequest {
    /// Total forward+backward compute for the workload.
    pub total_flops: f64,
    /// Total model weight footprint in bytes.
    pub weight_bytes: u64,
    /// Key/value cache footprint in bytes.
    pub kv_bytes: u64,
    /// Number of transformer layers (0 means "unknown / single block").
    pub layers: usize,
    /// Number of MoE experts (1 means dense model).
    pub experts: usize,
    /// Sequence / context length in tokens.
    pub seq_len: usize,
    /// Desired number of data-parallel replicas for throughput.
    pub replicas: usize,
}

impl Default for ParallelRequest {
    fn default() -> Self {
        Self {
            total_flops: 1e12,
            weight_bytes: 1_000_000_000,
            kv_bytes: 0,
            layers: 12,
            experts: 1,
            seq_len: 2048,
            replicas: 1,
        }
    }
}

/// The resolved parallelism degrees and the process groups that realize them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelPlan {
    pub groups: Vec<ParallelGroup>,
    /// `(mode, degree)` pairs in deterministic order: TP, PP, DP, EP, CP.
    pub mode_sizes: Vec<(ParallelMode, usize)>,
    pub reason: String,
}

impl ParallelPlan {
    /// Degree for a given mode (defaults to 1 when absent).
    pub fn degree(&self, mode: ParallelMode) -> usize {
        self.mode_sizes
            .iter()
            .find(|(m, _)| *m == mode)
            .map(|(_, d)| *d)
            .unwrap_or(1)
    }

    /// Validate every group in the plan against `world_size`.
    pub fn validate_groups(&self, world_size: usize) -> Result<()> {
        for group in &self.groups {
            if group.world_size != world_size {
                bail!(
                    "group '{}' declares world_size {} but plan has {}",
                    group.name,
                    group.world_size,
                    world_size
                );
            }
            group.validate()?;
        }
        Ok(())
    }

    /// Human-readable summary of the plan.
    pub fn describe(&self) -> String {
        let mut out = String::from("ParallelPlan:\n");
        for (mode, size) in &self.mode_sizes {
            out.push_str(&format!("  {:<8} degree {}\n", format!("{:?}", mode), size));
        }
        out.push_str(&format!("  reason: {}\n", self.reason));
        out.push_str(&format!("  groups: {}\n", self.groups.len()));
        for group in &self.groups {
            out.push_str(&format!("    {}\n", group.describe()));
        }
        out
    }
}

/// Largest divisor of `n` that is `<= target` (and `>= 1`).
///
/// Degrees are snapped to divisors of `world_size` so every mode's groups form
/// an exact partition of the ranks.
fn largest_divisor_at_most(target: usize, n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    let t = target.clamp(1, n);
    (1..=t).rev().find(|d| n % d == 0).unwrap_or(1)
}

/// Number of chunks needed so no chunk exceeds `chunk_bytes`.
fn chunks_for(total_bytes: u64, chunk_bytes: u64) -> usize {
    if total_bytes == 0 || chunk_bytes == 0 {
        return 1;
    }
    ((total_bytes as f64 / chunk_bytes as f64).ceil() as usize).max(1)
}

fn groups_for_mode(mode: ParallelMode, degree: usize, world_size: usize) -> Vec<ParallelGroup> {
    let degree = degree.clamp(1, world_size);
    let group_count = world_size / degree;
    (0..group_count)
        .map(|g| {
            let start = g * degree;
            let ranks = (start..start + degree).collect::<Vec<_>>();
            ParallelGroup::new(mode, format!("{}_{}", mode.prefix(), g), ranks, world_size)
        })
        .collect()
}

/// Build a deterministic [`ParallelPlan`] for `req` on `world_size` ranks,
/// each with `memory_per_rank` bytes of usable memory.
pub fn plan(
    req: &ParallelRequest,
    world_size: usize,
    memory_per_rank: u64,
) -> Result<ParallelPlan> {
    if world_size == 0 {
        bail!("world_size must be greater than zero");
    }
    if memory_per_rank == 0 {
        bail!("memory_per_rank must be greater than zero");
    }

    let ws = world_size;
    let mem = memory_per_rank;
    let ws_f = ws as f64;
    let mem_f = mem as f64;
    let mut notes: Vec<String> = Vec::new();

    // --- Tensor parallelism: split matrices when the model does not fit even
    // when spread across every rank.
    let tp_target = if req.weight_bytes as f64 > mem_f * ws_f {
        chunks_for(req.weight_bytes, mem.saturating_mul(ws as u64))
    } else {
        1
    };
    let tp = largest_divisor_at_most(tp_target, ws);
    if tp > 1 {
        notes.push(format!(
            "TP={} ({} weight bytes exceed {} bytes x {} ranks)",
            tp, req.weight_bytes, mem, ws
        ));
    }

    // --- Pipeline parallelism: split layers if a single layer still does not
    // fit after TP, or if the model has many layers.
    let per_layer = if req.layers > 0 {
        req.weight_bytes as f64 / req.layers as f64
    } else {
        req.weight_bytes as f64
    };
    let per_layer_after_tp = per_layer / tp as f64;
    let many_layers = req.layers >= 32;
    let pp_target = if per_layer_after_tp > mem_f || many_layers {
        let need = if per_layer_after_tp > mem_f {
            (per_layer_after_tp / mem_f).ceil() as usize
        } else {
            1
        };
        need.max(if many_layers { 2 } else { 1 })
    } else {
        1
    };
    let pp = largest_divisor_at_most(pp_target, ws);
    if pp > 1 {
        notes.push(format!(
            "PP={} ({} layers, {:.0} bytes/layer after TP)",
            pp, req.layers, per_layer_after_tp
        ));
    }

    // --- Expert parallelism: shard experts for MoE models when there are
    // enough ranks (world_size >= experts / 2).
    let ep_target = if req.experts > 1 && ws >= req.experts / 2 {
        req.experts.min(ws)
    } else {
        1
    };
    let ep = largest_divisor_at_most(ep_target, ws);
    if ep > 1 {
        notes.push(format!(
            "EP={} ({} experts on {} ranks)",
            ep, req.experts, ws
        ));
    }

    // --- Data parallelism: honor the requested replica count.
    let dp_target = req.replicas.max(1).min(ws);
    let dp = largest_divisor_at_most(dp_target, ws);
    if dp > 1 {
        notes.push(format!("DP={} ({} replicas requested)", dp, req.replicas));
    }

    // --- Context parallelism: shard sequences longer than 8192 tokens.
    const CONTEXT_THRESHOLD: usize = 8192;
    let cp_target = if req.seq_len > CONTEXT_THRESHOLD {
        ((req.seq_len + CONTEXT_THRESHOLD - 1) / CONTEXT_THRESHOLD)
            .max(1)
            .min(ws)
    } else {
        1
    };
    let cp = largest_divisor_at_most(cp_target, ws);
    if cp > 1 {
        notes.push(format!(
            "CP={} (seq_len {} > {})",
            cp, req.seq_len, CONTEXT_THRESHOLD
        ));
    }

    let degrees: Vec<(ParallelMode, usize)> = vec![
        (ParallelMode::Tensor, tp),
        (ParallelMode::Pipeline, pp),
        (ParallelMode::Data, dp),
        (ParallelMode::Expert, ep),
        (ParallelMode::Context, cp),
    ];

    let mut groups = Vec::new();
    for (mode, degree) in &degrees {
        groups.extend(groups_for_mode(*mode, *degree, ws));
    }

    let reason = if notes.is_empty() {
        "single-rank / no parallelism required".to_string()
    } else {
        notes.join("; ")
    };

    Ok(ParallelPlan {
        groups,
        mode_sizes: degrees,
        reason,
    })
}
