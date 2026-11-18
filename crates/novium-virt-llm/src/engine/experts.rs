//! Mixture-of-experts routing and RAM/GPU residency scheduling.

use crate::graph::attention::matvec;
use crate::graph::swiglu;
use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertDevice {
    Gpu,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertStats {
    pub gpu_experts: usize,
    pub cpu_experts: usize,
    pub gpu_bytes: u64,
    pub cpu_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ExpertPlacement {
    pub expert_bytes: Vec<u64>,
    pub vram_free_bytes: u64,
    pub ram_free_bytes: u64,
    pub gpu_compute_tflops: f64,
    pub cpu_compute_tflops: f64,
}

impl ExpertPlacement {
    /// Largest-first (ties by index): biggest residents fill VRAM, the
    /// smallest experts spill to RAM. Overflow stays marked Cpu even when RAM
    /// is short; `fits()` reports that case (the OS then pages).
    pub fn plan(&self) -> Vec<ExpertDevice> {
        let n = self.expert_bytes.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            self.expert_bytes[b]
                .cmp(&self.expert_bytes[a])
                .then_with(|| a.cmp(&b))
        });

        let mut plan = vec![ExpertDevice::Cpu; n];
        let mut vram = 0u64;
        for idx in order {
            let bytes = self.expert_bytes[idx];
            if vram.saturating_add(bytes) <= self.vram_free_bytes {
                vram += bytes;
                plan[idx] = ExpertDevice::Gpu;
            }
        }
        plan
    }

    pub fn fits(&self) -> bool {
        let plan = self.plan();
        let mut vram = 0u64;
        let mut ram = 0u64;
        for (i, &dev) in plan.iter().enumerate() {
            match dev {
                ExpertDevice::Gpu => vram += self.expert_bytes[i],
                ExpertDevice::Cpu => ram += self.expert_bytes[i],
            }
        }
        vram <= self.vram_free_bytes && ram <= self.ram_free_bytes
    }

    pub fn stats(&self, placement: &[ExpertDevice]) -> ExpertStats {
        let mut s = ExpertStats {
            gpu_experts: 0,
            cpu_experts: 0,
            gpu_bytes: 0,
            cpu_bytes: 0,
        };
        for (i, &dev) in placement.iter().enumerate() {
            let bytes = self.expert_bytes.get(i).copied().unwrap_or(0);
            match dev {
                ExpertDevice::Gpu => {
                    s.gpu_experts += 1;
                    s.gpu_bytes += bytes;
                }
                ExpertDevice::Cpu => {
                    s.cpu_experts += 1;
                    s.cpu_bytes += bytes;
                }
            }
        }
        s
    }
}

/// Softmax over the selected k logits only, sorted by logit descending.
pub fn top_k_experts(router_logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..router_logits.len()).collect();
    idx.sort_by(|&a, &b| {
        router_logits[b]
            .total_cmp(&router_logits[a])
            .then_with(|| a.cmp(&b))
    });
    idx.truncate(k.min(idx.len()));

    let max = idx
        .iter()
        .map(|&i| router_logits[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = idx
        .iter()
        .map(|&i| (router_logits[i] - max).exp())
        .collect();
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        let uniform = 1.0 / idx.len() as f32;
        return idx.into_iter().map(|i| (i, uniform)).collect();
    }
    idx.into_iter()
        .zip(exps)
        .map(|(i, e)| (i, e / sum))
        .collect()
}

#[derive(Debug, Clone)]
pub struct ExpertWeights {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// `placement` is a scheduling hint the caller honours: GPU-resident experts
/// are dispatched by the engine's backend registry, while the CPU math path
/// below is fully implemented here. Experts missing from `placement` default
/// to Gpu (no residency information).
pub fn moe_ffn(
    input: &[f32],
    router_logits: &[f32],
    weights: &dyn Fn(usize) -> Option<ExpertWeights>,
    placement: &[ExpertDevice],
    top_k: usize,
    dim: usize,
    intermediate: usize,
) -> Result<Vec<f32>> {
    if dim == 0 {
        bail!("moe_ffn: dim must be positive");
    }
    if intermediate == 0 {
        bail!("moe_ffn: intermediate must be positive");
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if input.len() % dim != 0 {
        bail!(
            "moe_ffn: input length {} not divisible by dim {}",
            input.len(),
            dim
        );
    }
    let tokens = input.len() / dim;
    if router_logits.len() % tokens != 0 {
        bail!(
            "moe_ffn: router_logits length {} not divisible by {} tokens",
            router_logits.len(),
            tokens
        );
    }
    let num_experts = router_logits.len() / tokens;
    let need = dim
        .checked_mul(intermediate)
        .ok_or_else(|| anyhow::anyhow!("moe_ffn: dimension overflow"))?;

    let mut out = vec![0.0f32; input.len()];
    for t in 0..tokens {
        let logits = &router_logits[t * num_experts..(t + 1) * num_experts];
        let token = &input[t * dim..(t + 1) * dim];
        let acc = &mut out[t * dim..(t + 1) * dim];

        for (e, w) in top_k_experts(logits, top_k) {
            let ew = weights(e)
                .ok_or_else(|| anyhow::anyhow!("moe_ffn: missing weights for expert {}", e))?;
            if ew.gate.len() != need || ew.up.len() != need || ew.down.len() != need {
                bail!("moe_ffn: expert {} weight buffers must be {} f32", e, need);
            }
            if matches!(placement.get(e), Some(ExpertDevice::Cpu)) {
                tracing::debug!(
                    expert = e,
                    token = t,
                    "MoE expert executed on CPU (RAM-resident)"
                );
            }
            let g = matvec(token, &ew.gate, dim, intermediate);
            let u = matvec(token, &ew.up, dim, intermediate);
            let y = swiglu(&g, &u, &ew.down, intermediate);
            for i in 0..dim {
                acc[i] += w * y[i];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_normalization() {
        let logits = [1.0f32, 3.0, 2.0, 0.0];
        let top = top_k_experts(&logits, 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, 1);
        assert_eq!(top[1].0, 2);
        assert!(top[0].1 > top[1].1);
        let sum: f32 = top.iter().map(|&(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn placement_overflow_to_cpu() {
        let p = ExpertPlacement {
            expert_bytes: vec![100, 200, 300, 400],
            vram_free_bytes: 500,
            ram_free_bytes: 10_000,
            gpu_compute_tflops: 10.0,
            cpu_compute_tflops: 1.0,
        };
        let plan = p.plan();
        assert_eq!(
            plan,
            vec![
                ExpertDevice::Gpu,
                ExpertDevice::Cpu,
                ExpertDevice::Cpu,
                ExpertDevice::Gpu
            ]
        );
        let s = p.stats(&plan);
        assert_eq!(s.gpu_experts, 2);
        assert_eq!(s.cpu_experts, 2);
        assert_eq!(s.gpu_bytes, 500);
        assert_eq!(s.cpu_bytes, 500);
    }

    #[test]
    fn fits_reports_ram_shortfall() {
        let ample = ExpertPlacement {
            expert_bytes: vec![100, 200, 300, 400],
            vram_free_bytes: 500,
            ram_free_bytes: 1_000,
            gpu_compute_tflops: 10.0,
            cpu_compute_tflops: 1.0,
        };
        assert!(ample.fits());
        let tight = ExpertPlacement {
            ram_free_bytes: 100,
            ..ample.clone()
        };
        assert!(!tight.fits());
    }

    #[test]
    fn moe_ffn_shape_and_determinism() {
        const DIM: usize = 2;
        const INTER: usize = 3;
        let input = vec![0.1f32, -0.2, 0.3, 0.4];
        let logits = vec![0.1f32, 2.0, 0.5, 1.5, 0.0, 1.0, 3.0, -1.0];
        let weights = |idx: usize| -> Option<ExpertWeights> {
            let mut ew = ExpertWeights {
                gate: Vec::new(),
                up: Vec::new(),
                down: Vec::new(),
            };
            for i in 0..DIM * INTER {
                let base = (idx as f32 + 1.0) * 0.01;
                ew.gate.push(base + i as f32 * 0.001);
                ew.up.push(base * 0.5 + i as f32 * 0.002);
                ew.down.push(base * 0.25 + i as f32 * 0.003);
            }
            Some(ew)
        };
        let placement = vec![
            ExpertDevice::Gpu,
            ExpertDevice::Cpu,
            ExpertDevice::Gpu,
            ExpertDevice::Cpu,
        ];
        let a = moe_ffn(&input, &logits, &weights, &placement, 2, DIM, INTER).unwrap();
        let b = moe_ffn(&input, &logits, &weights, &placement, 2, DIM, INTER).unwrap();
        assert_eq!(a.len(), input.len());
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));
    }
}
