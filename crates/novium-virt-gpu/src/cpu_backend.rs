//! Pure-CPU implementation of [`ComputeBackend`].
//!
//! This backend needs no GPU, no driver and no device SDK: every `DmaBuf` is a
//! 64-byte-aligned window into a host-owned `Vec<u8>`. The owner of the backing
//! storage is this struct, keyed by the aligned pointer address that is handed
//! out to callers.
//!
//! # Safety / drop ownership
//!
//! A [`DmaBuf`] drops by calling a *driver* free function (`cuMemFree_v2`,
//! `hipFree`, an oneAPI SVM free symbol). Those functions only release memory
//! that the corresponding driver itself allocated; a host `Vec` pointer is not
//! a driver allocation, so those calls are rejected and never touch our host
//! memory. The real backing `Vec`s are released exactly once by
//! [`CpuBackend::drop`]. Kernel ops copy through the host mirror, so no backend
//! method ever keeps a borrow of the map while computing.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{anyhow, ensure, Result};
use novium_virt_kernels::{matmul_f32, rmsnorm_inplace, rope_inplace, silu_mul_into};
use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

/// Alignment (in bytes) of every host allocation handed out as a `DmaBuf`.
/// 64 bytes is a cache line and is also comfortably more than `align_of::<f32>()`.
const HOST_ALIGN: usize = 64;

/// Backing storage for one `DmaBuf`. `base` owns the heap memory; `offset` is
/// the alignment skew and `len` is the usable window exposed to the caller.
struct Allocation {
    base: Vec<u8>,
    offset: usize,
    len: usize,
}

/// Encode f32 values into little-endian bytes (portable, alignment-safe).
pub fn f32_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decode little-endian bytes into f32 values.
pub fn bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len() % 4 == 0,
        "f32 byte buffer length {} is not a multiple of 4",
        bytes.len()
    );
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// A compute backend that runs everything on the host CPU.
pub struct CpuBackend {
    device_name: String,
    device_id: i32,
    allocations: Mutex<HashMap<usize, Allocation>>,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    /// Create a CPU backend with the canonical device name `cpu-fallback`.
    pub fn new() -> Self {
        Self {
            device_name: "cpu-fallback".to_string(),
            device_id: 0,
            allocations: Mutex::new(HashMap::new()),
        }
    }

    fn guard(&self) -> Result<MutexGuard<'_, HashMap<usize, Allocation>>> {
        self.allocations
            .lock()
            .map_err(|_| anyhow!("CpuBackend allocation lock poisoned"))
    }

    fn key(buf: &DmaBuf) -> usize {
        buf.as_ptr() as usize
    }

    /// Copy the usable bytes of a buffer out into an owned `Vec`.
    fn read_bytes(&self, buf: &DmaBuf) -> Result<Vec<u8>> {
        let guard = self.guard()?;
        let a = guard
            .get(&Self::key(buf))
            .ok_or_else(|| anyhow!("DmaBuf was not allocated by this CpuBackend"))?;
        Ok(a.base[a.offset..a.offset + a.len].to_vec())
    }

    /// Overwrite the leading bytes of a buffer.
    fn write_bytes(&self, buf: &DmaBuf, data: &[u8]) -> Result<()> {
        let mut guard = self.guard()?;
        let a = guard
            .get_mut(&Self::key(buf))
            .ok_or_else(|| anyhow!("DmaBuf was not allocated by this CpuBackend"))?;
        ensure!(
            data.len() <= a.len,
            "write of {} bytes exceeds buffer of {} bytes",
            data.len(),
            a.len
        );
        a.base[a.offset..a.offset + data.len()].copy_from_slice(data);
        Ok(())
    }

    /// Read `elements` f32 values from a buffer.
    fn read_f32(&self, buf: &DmaBuf, elements: usize) -> Result<Vec<f32>> {
        let need = elements
            .checked_mul(4)
            .ok_or_else(|| anyhow!("f32 element count overflow"))?;
        let bytes = self.read_bytes(buf)?;
        ensure!(
            bytes.len() >= need,
            "f32 buffer too small: need {} bytes, have {}",
            need,
            bytes.len()
        );
        bytes_to_f32(&bytes[..need])
    }

    /// Write f32 values into a buffer.
    fn write_f32(&self, buf: &DmaBuf, values: &[f32]) -> Result<()> {
        self.write_bytes(buf, &f32_to_bytes(values))
    }
}

impl ComputeBackend for CpuBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::Cpu
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
        let total = bytes
            .checked_add(HOST_ALIGN - 1)
            .ok_or_else(|| anyhow!("allocation size overflow: {}", bytes))?;
        let mut base = vec![0u8; total];
        let base_addr = base.as_ptr() as usize;
        let aligned = (base_addr + HOST_ALIGN - 1) & !(HOST_ALIGN - 1);
        let offset = aligned - base_addr;
        let ptr = unsafe { base.as_mut_ptr().add(offset) };

        let mut guard = self.guard()?;
        guard.insert(
            aligned,
            Allocation {
                base,
                offset,
                len: bytes,
            },
        );
        // `DmaBuf::drop` issues only a driver free, which is a no-op for a host
        // pointer. The Vec above is released by `CpuBackend::drop`.
        Ok(DmaBuf::new(ptr, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        self.write_bytes(device, host)
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        let bytes = self.read_bytes(device)?;
        ensure!(
            host.len() >= bytes.len(),
            "host destination {} bytes is smaller than buffer {} bytes",
            host.len(),
            bytes.len()
        );
        host[..bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }

    fn gemm_f32(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &DmaBuf,
        b: &DmaBuf,
        c: &DmaBuf,
    ) -> Result<()> {
        // GGUF-style layout: A is [m,k], B is [n,k] (rows = outputs), C is [m,n].
        let a_vals = self.read_f32(
            a,
            m.checked_mul(k)
                .ok_or_else(|| anyhow!("gemm m*k overflow"))?,
        )?;
        let b_vals = self.read_f32(
            b,
            n.checked_mul(k)
                .ok_or_else(|| anyhow!("gemm n*k overflow"))?,
        )?;
        let mut c_vals = vec![
            0.0f32;
            m.checked_mul(n)
                .ok_or_else(|| anyhow!("gemm m*n overflow"))?
        ];
        matmul_f32(&a_vals, &b_vals, &mut c_vals, m, n, k);
        self.write_f32(c, &c_vals)
    }

    fn rms_norm_f32(
        &self,
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()> {
        let mut x = self.read_f32(input, len)?;
        let w = self.read_f32(weight, len)?;
        rmsnorm_inplace(&mut x, &w, eps);
        self.write_f32(output, &x)
    }

    fn rope_f32(&self, input: &DmaBuf, pos: usize, head_dim: usize, theta: f32) -> Result<()> {
        ensure!(head_dim > 0, "head_dim must be non-zero");
        let elements = input.len() / 4;
        let mut x = self.read_f32(input, elements)?;
        rope_inplace(&mut x, head_dim, pos, theta);
        self.write_f32(input, &x)
    }

    fn silu_mul_f32(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()> {
        let g = self.read_f32(gate, len)?;
        let u = self.read_f32(up, len)?;
        let mut out = vec![0.0f32; len];
        silu_mul_into(&mut out, &g, &u);
        self.write_f32(output, &out)
    }

    fn synchronize(&self) -> Result<()> {
        // The CPU backend is fully synchronous: every op completes before return.
        Ok(())
    }
}

impl Drop for CpuBackend {
    fn drop(&mut self) {
        if let Ok(mut allocations) = self.allocations.lock() {
            // Release every host-owned backing Vec exactly once.
            allocations.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use novium_virt_kernels::{rmsnorm_inplace, rope_inplace, silu_mul_into};
    use std::sync::Arc;

    #[test]
    fn identity_and_alloc_copy_roundtrip() {
        let backend = CpuBackend::new();
        assert_eq!(backend.backend_type(), BackendType::Cpu);
        assert_eq!(backend.device_name(), "cpu-fallback");

        let buf = backend.alloc(256).unwrap();
        assert_eq!(buf.len(), 256);
        assert_eq!(
            buf.as_ptr() as usize % HOST_ALIGN,
            0,
            "buffer must be aligned"
        );

        let payload: Vec<u8> = (0..256).map(|i| (i * 7 + 3) as u8).collect();
        backend.copy_h2d(&payload, &buf).unwrap();

        let mut out = vec![0u8; 256];
        backend.copy_d2h(&buf, &mut out).unwrap();
        assert_eq!(out, payload);
        backend.synchronize().unwrap();
    }

    #[test]
    fn gemm_roundtrip_matches_host_kernel() {
        let backend = Arc::new(CpuBackend::new());
        let (m, n, k) = (3usize, 4usize, 5usize);
        let a: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.5 - 3.0).collect();
        let b: Vec<f32> = (0..n * k).map(|i| i as f32 * -0.25 + 2.0).collect();

        let a_buf = backend.alloc(m * k * 4).unwrap();
        let b_buf = backend.alloc(n * k * 4).unwrap();
        let c_buf = backend.alloc(m * n * 4).unwrap();
        backend.copy_h2d(&f32_to_bytes(&a), &a_buf).unwrap();
        backend.copy_h2d(&f32_to_bytes(&b), &b_buf).unwrap();

        backend.gemm_f32(m, n, k, &a_buf, &b_buf, &c_buf).unwrap();

        let mut c_bytes = vec![0u8; m * n * 4];
        backend.copy_d2h(&c_buf, &mut c_bytes).unwrap();
        let got = bytes_to_f32(&c_bytes).unwrap();

        let mut expected = vec![0.0f32; m * n];
        matmul_f32(&a, &b, &mut expected, m, n, k);
        assert_eq!(got.len(), expected.len());
        for (g, e) in got.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-4, "gemm mismatch: {} vs {}", g, e);
        }
    }

    #[test]
    fn fused_kernels_roundtrip() {
        let backend = CpuBackend::new();
        let len = 32usize;
        let x: Vec<f32> = (0..len).map(|i| (i as f32 - 8.0) * 0.25).collect();
        let w: Vec<f32> = (0..len).map(|i| 1.0 + (i % 3) as f32 * 0.5).collect();
        let up: Vec<f32> = (0..len).map(|i| (i % 5) as f32 * 0.3).collect();

        let in_buf = backend.alloc(len * 4).unwrap();
        let w_buf = backend.alloc(len * 4).unwrap();
        let up_buf = backend.alloc(len * 4).unwrap();
        let out_buf = backend.alloc(len * 4).unwrap();
        backend.copy_h2d(&f32_to_bytes(&x), &in_buf).unwrap();
        backend.copy_h2d(&f32_to_bytes(&w), &w_buf).unwrap();
        backend.copy_h2d(&f32_to_bytes(&up), &up_buf).unwrap();

        // rms_norm_f32 writes to a distinct output buffer.
        backend
            .rms_norm_f32(&in_buf, &w_buf, &out_buf, len, 1e-6)
            .unwrap();
        let mut out_bytes = vec![0u8; len * 4];
        backend.copy_d2h(&out_buf, &mut out_bytes).unwrap();
        let got_norm = bytes_to_f32(&out_bytes).unwrap();
        let mut want_norm = x.clone();
        rmsnorm_inplace(&mut want_norm, &w, 1e-6);
        for (g, e) in got_norm.iter().zip(&want_norm) {
            assert!((g - e).abs() < 1e-5);
        }

        // rope_f32 is in-place on the input buffer.
        backend.rope_f32(&in_buf, 3, 8, 10000.0).unwrap();
        let mut rope_bytes = vec![0u8; len * 4];
        backend.copy_d2h(&in_buf, &mut rope_bytes).unwrap();
        let got_rope = bytes_to_f32(&rope_bytes).unwrap();
        let mut want_rope = x.clone();
        rope_inplace(&mut want_rope, 8, 3, 10000.0);
        for (g, e) in got_rope.iter().zip(&want_rope) {
            assert!((g - e).abs() < 1e-5);
        }

        // silu_mul_f32.
        backend
            .silu_mul_f32(&in_buf, &up_buf, &out_buf, len)
            .unwrap();
        let mut out_bytes = vec![0u8; len * 4];
        backend.copy_d2h(&out_buf, &mut out_bytes).unwrap();
        let got_silu = bytes_to_f32(&out_bytes).unwrap();
        let mut want_silu = vec![0.0f32; len];
        silu_mul_into(&mut want_silu, &got_rope, &up);
        for (g, e) in got_silu.iter().zip(&want_silu) {
            assert!((g - e).abs() < 1e-4);
        }
    }

    #[test]
    fn buffer_survives_backend_drop() {
        let backend = CpuBackend::new();
        let buf = backend.alloc(64).unwrap();
        backend.copy_h2d(&[9u8; 64], &buf).unwrap();
        drop(backend);
        // Dropping the DmaBuf after the backend must be harmless: its drop only
        // issues a driver free (rejected for host pointers), never a Rust free.
        drop(buf);
    }
}
