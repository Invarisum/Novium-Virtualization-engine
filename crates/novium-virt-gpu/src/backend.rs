//! Compute backend trait. The only accelerator implementation is CUDA;
//! `CpuBackend` is the verified host fallback. Legacy variant names are kept
//! so downstream enums and serialized configs remain compatible.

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

    fn silu_mul_f32(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()>;

    fn synchronize(&self) -> Result<()>;
}

#[derive(Debug, Clone)]
pub struct BackendInfo {
    pub backend_type: BackendType,
    pub device_name: String,
    pub total_memory: u64,
    pub compute_capability: Option<(u32, u32)>,
}
