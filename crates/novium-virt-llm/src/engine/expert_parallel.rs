//! Sparse MoE expert-parallel (EP) dispatch/combine with top-k routing.
//!
//! Experts are sharded contiguously across ranks: an expert `e` lives on
//! `e / experts_per_rank`. For every token the top-k router selects experts
//! and normalized gates. [`dispatch`] groups token vectors by the rank that
//! owns each selected expert; [`combine`] folds the expert outputs back into
//! per-token tensors using those gates.
//!
//! This module is transport-free: the caller wires the actual collective
//! (an all-to-all, emulated as all-gather + local slice) around the payloads.

use crate::engine::experts::top_k_experts;
use anyhow::{anyhow, bail, Result};

#[derive(Debug, Clone)]
pub struct ExpertParallelConfig {
    pub world_size: usize,
    pub rank: usize,
    pub experts: usize,
    pub experts_per_rank: usize,
    pub top_k: usize,
}

impl ExpertParallelConfig {
    /// Contiguous sharding with ceiling division so every expert has an owner
    /// even when `experts` is not a multiple of `world_size`.
    pub fn new(world_size: usize, rank: usize, experts: usize, top_k: usize) -> Self {
        let experts_per_rank = if world_size == 0 {
            0
        } else {
            experts / world_size + usize::from(experts % world_size != 0)
        };
        Self {
            world_size,
            rank,
            experts,
            experts_per_rank,
            top_k,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.world_size == 0 {
            bail!("expert parallel: world_size must be positive");
        }
        if self.rank >= self.world_size {
            bail!(
                "expert parallel: rank {} out of range for world_size {}",
                self.rank,
                self.world_size
            );
        }
        if self.experts == 0 {
            bail!("expert parallel: experts must be positive");
        }
        if self.top_k == 0 {
            bail!("expert parallel: top_k must be positive");
        }
        if self.top_k > self.experts {
            bail!(
                "expert parallel: top_k {} exceeds experts {}",
                self.top_k,
                self.experts
            );
        }
        if self.experts_per_rank == 0 {
            bail!("expert parallel: experts_per_rank must be positive");
        }
        let capacity = self
            .experts_per_rank
            .checked_mul(self.world_size)
            .ok_or_else(|| anyhow!("expert parallel: shard capacity overflow"))?;
        if capacity < self.experts {
            bail!(
                "expert parallel: experts_per_rank {} * world_size {} cannot cover {} experts",
                self.experts_per_rank,
                self.world_size,
                self.experts
            );
        }
        Ok(())
    }
}

/// Owning rank of an expert under contiguous sharding.
///
/// A degenerate config (`experts_per_rank == 0`) maps everything to rank 0
/// rather than panicking; callers should `validate()` first.
pub fn expert_owner(expert: usize, cfg: &ExpertParallelConfig) -> usize {
    if cfg.experts_per_rank == 0 {
        0
    } else {
        expert / cfg.experts_per_rank
    }
}

/// Route every token to its top-k experts with softmax-normalized gate
/// weights. `router_logits` is a flat `[tokens, experts]` buffer.
pub fn route(router_logits: &[f32], cfg: &ExpertParallelConfig) -> Result<Vec<Vec<(usize, f32)>>> {
    cfg.validate()?;
    if router_logits.is_empty() {
        return Ok(Vec::new());
    }
    if router_logits.len() % cfg.experts != 0 {
        bail!(
            "route: router_logits length {} not divisible by experts {}",
            router_logits.len(),
            cfg.experts
        );
    }
    let tokens = router_logits.len() / cfg.experts;
    let mut routes = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let logits = &router_logits[t * cfg.experts..(t + 1) * cfg.experts];
        routes.push(top_k_experts(logits, cfg.top_k));
    }
    Ok(routes)
}

/// Build per-destination-rank payloads of `(token_index, expert_id, token_vector)`.
/// The gate weight is intentionally left out: each rank recomputes it from
/// `routes` during [`combine`].
pub fn dispatch(
    tokens: &[Vec<f32>],
    routes: &[Vec<(usize, f32)>],
    cfg: &ExpertParallelConfig,
) -> Result<Vec<Vec<(usize, usize, Vec<f32>)>>> {
    cfg.validate()?;
    if tokens.len() != routes.len() {
        bail!(
            "dispatch: {} tokens but {} route rows",
            tokens.len(),
            routes.len()
        );
    }
    let mut payloads: Vec<Vec<(usize, usize, Vec<f32>)>> =
        (0..cfg.world_size).map(|_| Vec::new()).collect();
    for (t, token) in tokens.iter().enumerate() {
        for &(expert, _weight) in &routes[t] {
            if expert >= cfg.experts {
                bail!(
                    "dispatch: expert {} out of range (experts {})",
                    expert,
                    cfg.experts
                );
            }
            let owner = expert_owner(expert, cfg);
            if owner >= cfg.world_size {
                bail!(
                    "dispatch: expert {} maps to owner {} outside world_size {}",
                    expert,
                    owner,
                    cfg.world_size
                );
            }
            payloads[owner].push((t, expert, token.clone()));
        }
    }
    Ok(payloads)
}

/// Weighted-sum local expert outputs back into `[tokens, dim]` tensors.
/// A routed expert with no matching result contributes zero (and so do
/// non-routed experts), which makes partial/failed results safe to combine.
pub fn combine(
    local_results: &[(usize, usize, Vec<f32>)],
    routes: &[Vec<(usize, f32)>],
    cfg: &ExpertParallelConfig,
    dim: usize,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    if dim == 0 {
        bail!("combine: dim must be positive");
    }
    let tokens = routes.len();
    let len = tokens
        .checked_mul(dim)
        .ok_or_else(|| anyhow!("combine: output size overflow"))?;
    let mut out = vec![0.0f32; len];
    for (token_index, expert_id, result) in local_results {
        if *token_index >= tokens {
            bail!(
                "combine: token index {} out of range ({} tokens)",
                token_index,
                tokens
            );
        }
        if *expert_id >= cfg.experts {
            bail!(
                "combine: expert {} out of range (experts {})",
                expert_id,
                cfg.experts
            );
        }
        if result.len() != dim {
            bail!(
                "combine: result for token {} expert {} has len {}, expected {}",
                token_index,
                expert_id,
                result.len(),
                dim
            );
        }
        let weight = routes[*token_index]
            .iter()
            .find(|(e, _)| e == expert_id)
            .map(|(_, w)| *w)
            .unwrap_or(0.0);
        if weight == 0.0 {
            continue;
        }
        let base = *token_index * dim;
        for i in 0..dim {
            out[base + i] += weight * result[i];
        }
    }
    Ok(out)
}

/// Load counters over per-rank dispatch payloads. `dispatched`/`received`
/// count token-expert assignments on the send/receive side of the exchange;
/// `max_tokens_per_rank` is the busiest rank's payload size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertParallelStats {
    pub dispatched: u64,
    pub received: u64,
    pub max_tokens_per_rank: usize,
}

pub fn stats(payloads: &[Vec<(usize, usize, Vec<f32>)>]) -> ExpertParallelStats {
    let mut dispatched = 0u64;
    let mut max_tokens_per_rank = 0usize;
    for payload in payloads {
        dispatched = dispatched.saturating_add(payload.len() as u64);
        max_tokens_per_rank = max_tokens_per_rank.max(payload.len());
    }
    ExpertParallelStats {
        dispatched,
        received: dispatched,
        max_tokens_per_rank,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expert_output(expert: usize, token: &[f32]) -> Vec<f32> {
        token
            .iter()
            .map(|&v| v * (expert as f32 + 1.0) + 0.25)
            .collect()
    }

    #[test]
    fn dispatch_combine_matches_serial_moe() {
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        cfg.validate().unwrap();
        assert_eq!(cfg.experts_per_rank, 2);
        assert_eq!(expert_owner(0, &cfg), 0);
        assert_eq!(expert_owner(1, &cfg), 0);
        assert_eq!(expert_owner(2, &cfg), 1);
        assert_eq!(expert_owner(3, &cfg), 1);

        let dim = 2;
        let tokens: Vec<Vec<f32>> = vec![vec![0.5, -1.0], vec![0.25, 0.75], vec![-0.5, 2.0]];
        // token 0 -> experts {0,2}, token 1 -> {3,1}, token 2 -> {2,3}
        let logits = vec![
            3.0, 1.0, 2.0, 0.0, //
            0.0, 2.0, 1.0, 3.0, //
            1.0, 0.0, 3.0, 2.0, //
        ];

        let routes = route(&logits, &cfg).unwrap();
        assert_eq!(routes.len(), tokens.len());
        assert!(routes.iter().all(|r| r.len() == cfg.top_k));
        for r in &routes {
            let sum: f32 = r.iter().map(|&(_, w)| w).sum();
            assert!((sum - 1.0).abs() < 1e-6);
        }

        let payloads = dispatch(&tokens, &routes, &cfg).unwrap();
        assert_eq!(payloads.len(), cfg.world_size);
        let total: usize = payloads.iter().map(|p| p.len()).sum();
        assert_eq!(total, tokens.len() * cfg.top_k);
        // Every payload entry lands on the rank that owns its expert.
        for (rank, payload) in payloads.iter().enumerate() {
            for (_, expert, vec) in payload {
                assert_eq!(expert_owner(*expert, &cfg), rank);
                assert_eq!(vec.len(), dim);
            }
        }

        // Simulate expert compute on each rank, then combine.
        let mut local_results: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        for payload in &payloads {
            for (t, expert, vec) in payload {
                local_results.push((*t, *expert, expert_output(*expert, vec)));
            }
        }
        let got = combine(&local_results, &routes, &cfg, dim).unwrap();

        // Serial MoE reference using the same router + expert function.
        let mut expected = vec![0.0f32; tokens.len() * dim];
        for (t, row) in routes.iter().enumerate() {
            for (expert, w) in row {
                let y = expert_output(*expert, &tokens[t]);
                for i in 0..dim {
                    expected[t * dim + i] += w * y[i];
                }
            }
        }
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6, "combine {} != serial {}", a, b);
        }
        assert!(got.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn stats_counts_assignments_and_busiest_rank() {
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        let tokens = vec![vec![1.0], vec![2.0]];
        let logits = vec![1.0, 0.0, 0.5, 0.2, 0.1, 0.9, 0.3, 0.4];
        let routes = route(&logits, &cfg).unwrap();
        let payloads = dispatch(&tokens, &routes, &cfg).unwrap();
        let s = stats(&payloads);
        let total: usize = payloads.iter().map(|p| p.len()).sum();
        assert_eq!(s.dispatched, total as u64);
        assert_eq!(s.received, total as u64);
        assert_eq!(
            s.max_tokens_per_rank,
            payloads.iter().map(|p| p.len()).max().unwrap()
        );
        assert!(s.max_tokens_per_rank <= total);
    }

    #[test]
    fn validation_errors() {
        assert!(ExpertParallelConfig::new(0, 0, 4, 2).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 2, 4, 2).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 0, 0, 2).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 0, 4, 0).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 0, 4, 5).validate().is_err());
        ExpertParallelConfig::new(2, 1, 4, 2).validate().unwrap();

        // Non-divisible sharding still covers every expert.
        let odd = ExpertParallelConfig::new(3, 0, 4, 2);
        odd.validate().unwrap();
        assert_eq!(odd.experts_per_rank, 2);
        assert_eq!(expert_owner(3, &odd), 1);
        assert!(route(&[1.0, 2.0, 3.0], &odd).is_err());
    }

    #[test]
    fn combine_missing_results_are_zero_and_bad_shapes_rejected() {
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        let tokens = vec![vec![1.0, 2.0]];
        let logits = vec![1.0, 2.0, 0.0, 0.0];
        let routes = route(&logits, &cfg).unwrap();

        assert_eq!(combine(&[], &routes, &cfg, 2).unwrap(), vec![0.0, 0.0]);

        let expert = routes[0][0].0;
        let w = routes[0][0].1;
        let partial = vec![(0usize, expert, expert_output(expert, &tokens[0]))];
        let got = combine(&partial, &routes, &cfg, 2).unwrap();
        let expected: Vec<f32> = expert_output(expert, &tokens[0])
            .iter()
            .map(|v| w * v)
            .collect();
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6);
        }

        assert!(combine(&partial, &routes, &cfg, 0).is_err());
        assert!(combine(&[(0usize, expert, vec![1.0])], &routes, &cfg, 2).is_err());
        assert!(combine(&[(9usize, expert, vec![1.0, 2.0])], &routes, &cfg, 2).is_err());
        assert!(dispatch(&tokens, &[], &cfg).is_err());
    }
}
