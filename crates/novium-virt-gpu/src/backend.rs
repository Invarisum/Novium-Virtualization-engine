//! Vendor-neutral compute backend trait. Implementations: CUDA (validated),
//! ROCm, Metal, oneAPI and custom ASIC (ready for hardware), plus `CpuBackend`
//! as the verified host fallback.

use crate::buffer::DmaBuf;
use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendType {
    Cuda,
    Rocm,
    Metal,
    OneApi,
    CustomAsic,
    Cpu,
}

impl std::fmt::Display for BackendType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

pub trait ComputeBackend: Send + Sync {
    fn backend_type(&self) -> BackendType;

    fn device_name(&self) -> &str;

    fn alloc(&self, bytes: usize) -> Result<DmaBuf>;

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()>;

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()>;

    fn gemm_f32(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &DmaBuf,
        b: &DmaBuf,
        c: &DmaBuf,
    ) -> Result<()>;

    fn rms_norm_f32(
        &self,
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()>;

    fn rope_f32(&self, input: &DmaBuf, pos: usize, head_dim: usize, theta: f32) -> Result<()>;

    /// Qwen-style half-split RoPE: pair `i` with `i + head_dim/2`,
    /// `freq = theta^(-2i/head_dim)`, independently for every head.
    /// Backends without a device kernel use the verified host fallback.
    fn rope_half_split_f32(
        &self,
        input: &DmaBuf,
        pos: usize,
        head_dim: usize,
        heads: usize,
        theta: f32,
    ) -> Result<()> {
        if head_dim == 0 || head_dim % 2 != 0 || heads == 0 {
            return Ok(());
        }
        let n = heads * head_dim;
        let mut bytes = vec![0u8; n * 4];
        self.copy_d2h(input, &mut bytes)?;
        let mut x: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let half = head_dim / 2;
        for h in 0..heads {
            for i in 0..half {
                let angle = pos as f32 * theta.powf(-(2.0 * i as f32) / head_dim as f32);
                let c = angle.cos();
                let s = angle.sin();
                let x0 = x[h * head_dim + i];
                let x1 = x[h * head_dim + half + i];
                x[h * head_dim + i] = x0 * c - x1 * s;
                x[h * head_dim + half + i] = x1 * c + x0 * s;
            }
        }
        let out: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.copy_h2d(&out, input)
    }

    fn silu_mul_f32(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()>;

    /// Paged-attention decode: one thread per query head, streaming softmax
    /// over tokens `0..=pos`. Block table is device `u32` indices.
    /// Backends without a device kernel return `Err` so callers fall back.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention_f32(
        &self,
        _q: &DmaBuf,
        _k_blocks: &DmaBuf,
        _v_blocks: &DmaBuf,
        _block_table: &DmaBuf,
        _out: &DmaBuf,
        _tokens_per_block: usize,
        _kv_dim: usize,
        _head_dim: usize,
        _num_heads: usize,
        _num_kv_heads: usize,
        _pos: usize,
    ) -> Result<()> {
        anyhow::bail!("paged attention is not implemented on this backend")
    }

    fn synchronize(&self) -> Result<()>;
}

#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub backend_type: BackendType,
    pub device_name: String,
    pub total_memory: u64,
    pub compute_capability: Option<(u32, u32)>,
}
