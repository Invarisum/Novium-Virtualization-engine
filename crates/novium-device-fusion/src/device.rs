//! Device-level vocabulary for **Device Fusion**.
//!
//! A fused device is a single virtual device backed by several heterogeneous
//! physical chips (CPU, iGPU, dGPU, NPU, ASIC, MCU). Each chip contributes to
//! one or more [`FusionRole`]s, and the planner chooses the best contributor
//! for each role according to a [`FusionPolicy`]. Tensor parallelism is only
//! one of the mechanisms the fused device can use internally: the same memory
//! pool and enrollment model also covers role-based placement, KV-cache
//! offload and live migration.

use novium_virt_core::{Arch, DeviceSpec, SHARED_SYSTEM_RAM_MB};

/// Stable identifier of the single virtual device exposed by this crate.
pub const FUSED_DEVICE_ID: &str = "novium-fused0";

const MIB: u64 = 1024 * 1024;
/// Conservative capacity assumed when a spec reports shared system RAM.
const SHARED_RAM_BYTES: u64 = 8 * 1024 * MIB;
const COMPUTE_REF: f64 = 100.0; // TFLOPs at which the normalized score is 0.5
const BW_REF: f64 = 200.0; // GB/s at which the normalized score is 0.5
const MEM_REF: f64 = 64.0 * 1024.0 * 1024.0 * 1024.0; // 64 GiB
const LAT_REF: f64 = 5.0; // microseconds

/// Logical job a physical chip can take inside a fused device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum FusionRole {
    /// Compute-bound prompt ingestion.
    Prefill,
    /// Latency-bound token-by-token generation.
    Decode,
    /// Bandwidth-bound attention / KV-cache work.
    Attention,
    /// Sparse expert (MoE) dispatch.
    Expert,
    /// Spillover storage and compute for data that does not fit on a fast chip.
    Offload,
    /// Low-power orchestration, scheduling and control-plane work.
    Control,
}

/// Objective that steers role-to-chip placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionPolicy {
    /// Favour the lowest-interconnect-latency chip.
    Latency,
    /// Favour raw compute and memory bandwidth.
    Throughput,
    /// Favour efficiency and cool, unthrottled chips.
    Power,
    /// Favour the largest available memory pool.
    Memory,
    /// Strongly avoid hot or throttled chips.
    Thermal,
    /// Weighted blend of all signals (the default).
    Balanced,
}

impl Default for FusionPolicy {
    fn default() -> Self {
        Self::Balanced
    }
}

/// One physical chip enrolled in a fused (virtual) device.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionMember {
    pub id: String,
    pub arch: Arch,
    pub tflops: f64,
    pub mem_bw_gbps: f64,
    pub free_memory_bytes: u64,
    pub latency_us: f64,
    pub shared_memory: bool,
    pub thermal_c: f32,
    pub throttled: bool,
    pub can_tensor_parallel: bool,
}

impl FusionMember {
    /// Project a mesh [`DeviceSpec`] into a fusion member.
    ///
    /// Integrated GPUs and CPU architectures share system RAM; devices using
    /// the `SHARED_SYSTEM_RAM_MB` sentinel are given a conservative 8 GiB
    /// budget so arithmetic never overflows on `u64::MAX`.
    pub fn from_device(spec: &DeviceSpec) -> Self {
        let cpuish = matches!(spec.arch, Arch::X86_64 | Arch::Arm64 | Arch::Riscv64);
        let shared_memory = spec.is_integrated() || spec.vram_mb == SHARED_SYSTEM_RAM_MB || cpuish;
        let free_memory_bytes = if spec.vram_mb == SHARED_SYSTEM_RAM_MB {
            SHARED_RAM_BYTES
        } else {
            spec.vram_mb.saturating_mul(MIB)
        };
        let mem_bw_gbps = if spec.mem_bw_mbps.is_finite() {
            (spec.mem_bw_mbps / 1000.0).max(0.0)
        } else {
            0.0
        };
        let latency_us = if spec.latency_us.is_finite() {
            spec.latency_us.max(0.0)
        } else {
            0.0
        };
        let can_tensor_parallel = matches!(
            spec.arch,
            Arch::CudaGpu | Arch::RocmGpu | Arch::IntegratedGpu | Arch::CustomAsic | Arch::EdgeNpu
        );

        Self {
            id: spec.id.clone(),
            arch: spec.arch,
            tflops: if spec.tflops.is_finite() {
                spec.tflops.max(0.0)
            } else {
                0.0
            },
            mem_bw_gbps,
            free_memory_bytes,
            latency_us,
            shared_memory,
            // DeviceSpec has no telemetry channel; assume a cool device unless
            // it is reporting an almost fully loaded system.
            thermal_c: 45.0,
            throttled: spec.load_factor >= 0.95,
            can_tensor_parallel,
        }
    }

    /// Suitability of this chip for `role` under `policy`, higher is better.
    ///
    /// Every component is normalized into `[0, 1]` and the role weights sum to
    /// one, so scores stay comparable across chips with wildly different
    /// units. Policy terms are additive bonuses/rewards on top of the role
    /// baseline, which keeps the role ordering meaningful under every policy.
    pub fn score(&self, role: FusionRole, policy: &FusionPolicy) -> f64 {
        let compute = unit(self.tflops, COMPUTE_REF);
        let bw = unit(self.mem_bw_gbps, BW_REF);
        let lat = latency_score(self.latency_us);
        let mem = unit(self.free_memory_bytes as f64, MEM_REF);
        let cool = coolness(self);

        // [compute, bandwidth, latency, memory, coolness]
        let w = match role {
            FusionRole::Prefill => [0.55, 0.25, 0.05, 0.05, 0.10],
            FusionRole::Decode => [0.05, 0.15, 0.70, 0.05, 0.05],
            FusionRole::Attention => [0.20, 0.55, 0.15, 0.05, 0.05],
            FusionRole::Expert => [0.40, 0.25, 0.10, 0.20, 0.05],
            FusionRole::Offload => [0.05, 0.10, 0.05, 0.70, 0.10],
            FusionRole::Control => [0.05, 0.05, 0.45, 0.05, 0.40],
        };

        let mut score = w[0] * compute + w[1] * bw + w[2] * lat + w[3] * mem + w[4] * cool;

        // Architectural affinity: GPUs accelerate dense compute, iGPUs/NPUs
        // shine on latency-sensitive decode, CPUs/MCUs on control work.
        let gpu = matches!(
            self.arch,
            Arch::CudaGpu | Arch::RocmGpu | Arch::IntegratedGpu
        );
        let cpuish = matches!(self.arch, Arch::X86_64 | Arch::Arm64 | Arch::Riscv64);
        let expert_chip = matches!(self.arch, Arch::CudaGpu | Arch::RocmGpu | Arch::CustomAsic);
        let low_latency_chip = matches!(self.arch, Arch::IntegratedGpu | Arch::EdgeNpu);
        score += match role {
            FusionRole::Prefill | FusionRole::Attention if gpu => 0.10,
            FusionRole::Expert if expert_chip => 0.04,
            FusionRole::Decode if low_latency_chip => 0.06,
            FusionRole::Control if cpuish || self.arch == Arch::EdgeNpu => 0.05,
            _ => 0.0,
        };

        score += match policy {
            FusionPolicy::Latency => 0.30 * lat - 0.08 * compute,
            FusionPolicy::Throughput => 0.28 * compute + 0.16 * bw,
            FusionPolicy::Power => 0.35 * cool - 0.15 * compute,
            FusionPolicy::Memory => 0.40 * mem + 0.12 * f64::from(self.shared_memory),
            FusionPolicy::Thermal => 0.50 * cool - 0.10 * bw,
            FusionPolicy::Balanced => 0.0,
        };

        if score.is_finite() {
            score
        } else {
            0.0
        }
    }
}

/// Saturating `value / (value + reference)` normalized score.
#[inline]
fn unit(value: f64, reference: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 || !reference.is_finite() || reference <= 0.0 {
        0.0
    } else {
        value / (value + reference)
    }
}

/// Lower latency yields a higher score.
#[inline]
fn latency_score(latency_us: f64) -> f64 {
    if !latency_us.is_finite() {
        return 0.0;
    }
    LAT_REF / (LAT_REF + latency_us.max(0.0))
}

/// Thermal headroom in `[0.05, 1.0]`; throttled / hot chips score lower.
#[inline]
fn coolness(member: &FusionMember) -> f64 {
    let mut cool = 1.0;
    if member.throttled {
        cool -= 0.50;
    }
    if member.thermal_c.is_finite() && member.thermal_c > 70.0 {
        cool -= (((member.thermal_c - 70.0) as f64) / 120.0).min(0.35);
    }
    cool.clamp(0.05, 1.0)
}
