//! First-class profiling for low-end edge inference devices.
//!
//! This module turns a generic [`DeviceSpec`] into a conservative
//! [`EdgeProfile`] suitable for ARM/RISC-V SBCs, edge NPUs and
//! memory-constrained x86 machines. The generated profile drives batch size,
//! KV-cache sizing, prefill chunking, thread budgets and power capping without
//! requiring the caller to hand-tune each knob.

use super::{Arch, DeviceSpec, SHARED_SYSTEM_RAM_MB};

/// One byte mebibyte, used for all memory arithmetic in this module.
const MIB: u64 = 1024 * 1024;

/// Fraction of physical device memory that is actually usable for a workload
/// after the OS, driver and framebuffer reservations are accounted for.
const USABLE_NUM: u64 = 80;
const USABLE_DEN: u64 = 100;

/// Fixed runtime overhead (allocator metadata, activation scratch, scheduler
/// state) that must be reserved before weights and KV cache are placed.
const BASE_RUNTIME_OVERHEAD_BYTES: u64 = 96 * MIB;
/// Additional scratch space reserved per worker thread.
const PER_THREAD_SCRATCH_BYTES: u64 = 2 * MIB;

/// Coarse capability class derived from usable device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeTier {
    /// < 1 GiB of memory (microcontrollers, tiny SBCs).
    Nano,
    /// 1 GiB .. 4 GiB of memory (typical SBCs / small edge modules).
    Micro,
    /// >= 4 GiB of memory (edge boxes, embedded x86, small GPUs).
    Standard,
}

impl EdgeTier {
    /// Classify a device by its (dedicated) memory size in megabytes.
    ///
    /// Thresholds: `Nano` below 1024 MiB, `Micro` below 4096 MiB, otherwise
    /// `Standard`. The shared-system-RAM sentinel therefore classifies as
    /// `Standard`.
    pub fn from_memory_mb(vram_mb: u64) -> Self {
        if vram_mb < 1024 {
            EdgeTier::Nano
        } else if vram_mb < 4096 {
            EdgeTier::Micro
        } else {
            EdgeTier::Standard
        }
    }
}

/// Conservative inference configuration for one low-end device.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeProfile {
    pub tier: EdgeTier,
    /// Maximum number of sequences scheduled in one forward pass.
    pub max_batch: usize,
    /// Number of paged KV-cache blocks that fit in the KV budget.
    pub kv_blocks: usize,
    /// Size of a single KV-cache block in bytes.
    pub kv_block_bytes: usize,
    /// Maximum supported context length in tokens.
    pub max_seq_len: usize,
    /// Number of tensor-parallel shards (1 for almost all edge devices).
    pub tensor_parallel: usize,
    /// Whether the KV cache is stored in a 1-byte quantized format.
    pub quantize_kv: bool,
    /// Prefill chunk size in tokens.
    pub chunk_size: usize,
    /// Budget of CPU worker threads.
    pub thread_budget: usize,
    /// Conservative sustained power cap in Watts.
    pub power_cap_w: f32,
}

impl Default for EdgeProfile {
    /// A canonical Nano-class device (512 MiB ARM SBC, ~0.5 TFLOPs).
    fn default() -> Self {
        let nano = DeviceSpec {
            id: "edge-nano".into(),
            arch: Arch::Arm64,
            tflops: 0.5,
            vram_mb: 512,
            mem_bw_mbps: 3_200.0,
            latency_us: 1.0,
            numa_node: 0,
            pcie_addr: None,
            network_group: 0,
            load_factor: 0.0,
            supports_same_network_comm: true,
        };
        Self::for_device(&nano)
    }
}

/// Resolve the effective memory size in MiB for a device.
///
/// Integrated GPUs report [`SHARED_SYSTEM_RAM_MB`] instead of a concrete VRAM
/// count; we substitute a conservative shared-RAM assumption so arithmetic
/// cannot overflow on the `u64::MAX` sentinel.
fn effective_memory_mb(vram_mb: u64) -> u64 {
    if vram_mb == SHARED_SYSTEM_RAM_MB {
        8192
    } else {
        vram_mb
    }
}

/// Sanitize a hardware metric: non-finite / negative values become zero.
fn safe_metric(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

/// Runtime overhead in bytes for a given thread budget.
fn runtime_overhead_bytes(threads: usize) -> u64 {
    BASE_RUNTIME_OVERHEAD_BYTES
        .saturating_add((threads as u64).saturating_mul(PER_THREAD_SCRATCH_BYTES))
}

/// Convert total physical memory to the usable portion (the 80% rule).
fn usable_from_total(total: u64) -> u64 {
    total.saturating_mul(USABLE_NUM) / USABLE_DEN
}

/// Invert [`usable_from_total`] to recover an approximate physical capacity
/// from the KV budget that was carved out of it during `for_device`.
fn total_from_usable(usable: u64) -> u64 {
    usable.saturating_mul(USABLE_DEN) / USABLE_NUM
}

/// Reconstruct the implied physical capacity of the device a profile was
/// generated for. `kv_blocks * kv_block_bytes` is the KV portion of usable
/// memory; adding the runtime overhead yields the full usable amount.
fn implied_total_memory_bytes(profile: &EdgeProfile) -> u64 {
    let kv_budget = (profile.kv_blocks as u64)
        .saturating_mul(profile.kv_block_bytes as u64);
    total_from_usable(kv_budget.saturating_add(runtime_overhead_bytes(profile.thread_budget)))
}

impl EdgeProfile {
    /// Derive a conservative profile from a device specification.
    ///
    /// All numeric knobs grow monotonically with memory, compute and memory
    /// bandwidth. `arch` influences the quantization decision (edge NPUs almost
    /// always use int8 KV) and the power envelope; every other field is driven
    /// by the directly measurable resources so profiles stay comparable across
    /// accelerator families.
    pub fn for_device(spec: &DeviceSpec) -> Self {
        let vram_mb = effective_memory_mb(spec.vram_mb);
        let tier = EdgeTier::from_memory_mb(vram_mb);

        let tflops = safe_metric(spec.tflops);
        let bw = safe_metric(spec.mem_bw_mbps);

        // Worker threads: SBC-class CPUs start at four, with stepwise bumps for
        // stronger compute and wider memory subsystems. Hard-capped at 16.
        let mut thread_budget: usize = 4;
        if tflops >= 4.0 {
            thread_budget += 1;
        }
        if tflops >= 16.0 {
            thread_budget += 2;
        }
        if bw >= 25_000.0 {
            thread_budget += 1;
        }
        if bw >= 100_000.0 {
            thread_budget += 1;
        }
        thread_budget = thread_budget.min(16);

        // KV block granularity grows gently with tier; memory grows faster, so
        // the total block count is monotonic across tiers.
        let kv_block_bytes = match tier {
            EdgeTier::Nano => 128 * 1024,
            EdgeTier::Micro => 256 * 1024,
            EdgeTier::Standard => 512 * 1024,
        };

        let total_bytes = vram_mb.saturating_mul(MIB);
        let usable_bytes = usable_from_total(total_bytes);
        let kv_budget = usable_bytes.saturating_sub(runtime_overhead_bytes(thread_budget));
        let kv_blocks = (kv_budget / kv_block_bytes as u64).max(1) as usize;

        let mut max_batch = match tier {
            EdgeTier::Nano => 1,
            EdgeTier::Micro => 4,
            EdgeTier::Standard => 8,
        };
        if tflops >= 4.0 {
            max_batch += 1;
        }
        if tflops >= 16.0 {
            max_batch += 2;
        }

        let base_seq = match tier {
            EdgeTier::Nano => 512,
            EdgeTier::Micro => 2048,
            EdgeTier::Standard => 8192,
        };
        let seq_bonus = if bw >= 50_000.0 {
            base_seq
        } else if bw >= 25_000.0 {
            base_seq / 2
        } else {
            0
        };
        let max_seq_len = base_seq + seq_bonus;

        let tensor_parallel = if tier == EdgeTier::Standard
            && tflops >= 32.0
            && bw >= 100_000.0
        {
            2
        } else {
            1
        };

        // Memory-constrained tiers and NPUs quantize their KV cache; roomy
        // general-purpose devices keep full precision.
        let quantize_kv = tier != EdgeTier::Standard || spec.arch == Arch::EdgeNpu;

        let mut chunk_size = match tier {
            EdgeTier::Nano => 64,
            EdgeTier::Micro => 128,
            EdgeTier::Standard => 256,
        };
        if tflops >= 16.0 {
            chunk_size += 64;
        }

        let base_cap = match tier {
            EdgeTier::Nano => 5.0f32,
            EdgeTier::Micro => 15.0,
            EdgeTier::Standard => 65.0,
        };
        let mut power_cap_w = base_cap
            + (tflops as f32) * 1.5
            + (bw as f32) / 100_000.0 * 5.0;
        // NPUs trade raw clocks for efficiency and run in a tighter envelope.
        if spec.arch == Arch::EdgeNpu {
            power_cap_w *= 0.7;
        }
        let power_cap_w = power_cap_w.clamp(2.0, 300.0);

        Self {
            tier,
            max_batch,
            kv_blocks,
            kv_block_bytes,
            max_seq_len,
            tensor_parallel,
            quantize_kv,
            chunk_size,
            thread_budget,
            power_cap_w,
        }
    }
}

/// Whether `weight_bytes` plus `kv_bytes` fit in the device memory implied by
/// `profile`, accounting for the 80% usable fraction and fixed runtime
/// overhead. Additions saturate so oversized requests return `false` rather
/// than wrapping.
pub fn fits_in_memory(profile: &EdgeProfile, weight_bytes: u64, kv_bytes: u64) -> bool {
    let total = implied_total_memory_bytes(profile);
    let usable = usable_from_total(total);
    let needed = runtime_overhead_bytes(profile.thread_budget)
        .saturating_add(weight_bytes)
        .saturating_add(kv_bytes);
    usable >= needed
}

/// Estimate KV-cache footprint in bytes for `tokens` positions.
///
/// K and V are both counted (factor 2). Each element is 1 byte when the KV
/// cache is quantized to int8 and 2 bytes otherwise (fp16).
pub fn estimate_kv_bytes(
    profile: &EdgeProfile,
    layers: usize,
    kv_dim: usize,
    tokens: usize,
) -> u64 {
    let elem_bytes: u64 = if profile.quantize_kv { 1 } else { 2 };
    (layers as u64)
        .saturating_mul(kv_dim as u64)
        .saturating_mul(2)
        .saturating_mul(elem_bytes)
        .saturating_mul(tokens as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(vram_mb: u64, tflops: f64, bw: f64, arch: Arch) -> DeviceSpec {
        DeviceSpec {
            id: "test".into(),
            arch,
            tflops,
            vram_mb,
            mem_bw_mbps: bw,
            latency_us: 1.0,
            numa_node: 0,
            pcie_addr: None,
            network_group: 0,
            load_factor: 0.0,
            supports_same_network_comm: true,
        }
    }

    #[test]
    fn tier_thresholds() {
        assert_eq!(EdgeTier::from_memory_mb(0), EdgeTier::Nano);
        assert_eq!(EdgeTier::from_memory_mb(1023), EdgeTier::Nano);
        assert_eq!(EdgeTier::from_memory_mb(1024), EdgeTier::Micro);
        assert_eq!(EdgeTier::from_memory_mb(4095), EdgeTier::Micro);
        assert_eq!(EdgeTier::from_memory_mb(4096), EdgeTier::Standard);
        assert_eq!(EdgeTier::from_memory_mb(u64::MAX), EdgeTier::Standard);
    }

    #[test]
    fn profile_monotonicity() {
        // Fix the architecture and increase every resource metric; all numeric
        // knobs must be non-decreasing, and the quantization need non-increasing.
        let nano = EdgeProfile::for_device(&spec(512, 0.5, 3_200.0, Arch::Arm64));
        let micro = EdgeProfile::for_device(&spec(2048, 8.0, 50_000.0, Arch::Arm64));
        let standard = EdgeProfile::for_device(&spec(8192, 64.0, 200_000.0, Arch::Arm64));

        assert_eq!(nano.tier, EdgeTier::Nano);
        assert_eq!(micro.tier, EdgeTier::Micro);
        assert_eq!(standard.tier, EdgeTier::Standard);

        assert!(nano.max_batch <= micro.max_batch);
        assert!(micro.max_batch <= standard.max_batch);

        assert!(nano.kv_blocks <= micro.kv_blocks);
        assert!(micro.kv_blocks <= standard.kv_blocks);

        assert!(nano.kv_block_bytes <= micro.kv_block_bytes);
        assert!(micro.kv_block_bytes <= standard.kv_block_bytes);

        assert!(nano.max_seq_len <= micro.max_seq_len);
        assert!(micro.max_seq_len <= standard.max_seq_len);

        assert!(nano.tensor_parallel <= micro.tensor_parallel);
        assert!(micro.tensor_parallel <= standard.tensor_parallel);

        assert!(nano.chunk_size <= micro.chunk_size);
        assert!(micro.chunk_size <= standard.chunk_size);

        assert!(nano.thread_budget <= micro.thread_budget);
        assert!(micro.thread_budget <= standard.thread_budget);

        assert!(nano.power_cap_w <= micro.power_cap_w);
        assert!(micro.power_cap_w <= standard.power_cap_w);

        assert!(nano.quantize_kv >= micro.quantize_kv);
        assert!(micro.quantize_kv >= standard.quantize_kv);

        // The default profile is a Nano profile.
        assert_eq!(EdgeProfile::default().tier, EdgeTier::Nano);
    }

    #[test]
    fn fits_in_memory_boundary() {
        let p = EdgeProfile::for_device(&spec(512, 0.5, 3_200.0, Arch::Arm64));
        let usable = usable_from_total(implied_total_memory_bytes(&p));
        let overhead = runtime_overhead_bytes(p.thread_budget);
        let capacity = usable - overhead;

        // Exactly at the boundary it fits; one byte more does not.
        assert!(fits_in_memory(&p, 0, capacity));
        assert!(!fits_in_memory(&p, 0, capacity + 1));
        assert!(!fits_in_memory(&p, u64::MAX, u64::MAX));
    }

    #[test]
    fn kv_estimate_with_and_without_quantization() {
        let mut p = EdgeProfile::for_device(&spec(512, 0.5, 3_200.0, Arch::Arm64));
        p.quantize_kv = true;
        let quantized = estimate_kv_bytes(&p, 32, 512, 1024);
        p.quantize_kv = false;
        let full = estimate_kv_bytes(&p, 32, 512, 1024);

        // K + V, 32 layers, kv_dim 512, 1024 tokens, 1 byte (int8) vs 2 (fp16).
        assert_eq!(quantized, 2 * 32 * 512 * 1024);
        assert_eq!(full, 2 * 32 * 512 * 1024 * 2);
        assert_eq!(full, quantized * 2);

        // Zero tokens costs nothing.
        assert_eq!(estimate_kv_bytes(&p, 32, 512, 0), 0);
    }
}
