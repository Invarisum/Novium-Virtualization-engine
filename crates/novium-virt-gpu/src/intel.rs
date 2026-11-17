//! Intel oneAPI backend via dynamic loading.
//! Uses oneMKL for GEMM and Level Zero / oneAPI runtime for memory management.
//!
//! Device-native fused kernels (rms_norm / RoPE / SiLU-mul) are CUDA-only for
//! now — `cuda.rs` embeds PTX JIT kernels. This backend implements those ops
//! with an equivalent host fallback (D2H -> CPU kernels -> H2D) so they are
//! never silent no-ops.
//!
//! Shared-memory semantics: integrated Intel GPUs (Iris/UHD) have no private
//! VRAM. For devices whose name matches
//! [`crate::dispatch::is_integrated`], `alloc` prefers OpenCL-style shared
//! virtual memory exposed by the shim (`nve_oneapi_svm_alloc`, same ABI as
//! `nve_oneapi_alloc`) so the buffer is backed by system RAM and shared between
//! host and device. If the shim lacks the symbol or the allocation fails, it
//! falls back to the ordinary `nve_oneapi_alloc`. SVM copies still go through
//! the shim copy helpers (which handle SVM map/coherence), and SVM buffers are
//! freed by the corresponding shim free symbol in `DmaBuf::drop`.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{Context, Result};
use libloading::{Library, Symbol};
use std::sync::Mutex;

pub struct OneApiBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
}

unsafe impl Send for OneApiBackend {}
unsafe impl Sync for OneApiBackend {}

impl OneApiBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        let lib = unsafe { Library::new(oneapi_lib_name()) }
            .context("oneAPI library not found")?;

        let ctx_create: Symbol<unsafe extern "C" fn(*mut u64, i32) -> i32> =
            unsafe { lib.get(b"nve_oneapi_ctx_create") }?;
        let mut ctx = 0u64;
        let result = unsafe { ctx_create(&mut ctx, device_id) };
        if result != 0 {
            anyhow::bail!("oneAPI context creation failed with error {}", result);
        }

        let ctx_name: Symbol<unsafe extern "C" fn(u64, *mut i8, i32) -> i32> =
            unsafe { lib.get(b"nve_oneapi_device_name") }?;
        let mut name_buf = vec![0i8; 256];
        let result = unsafe { ctx_name(ctx, name_buf.as_mut_ptr(), 256) };
        if result != 0 {
            anyhow::bail!("oneAPI device name query failed with error {}", result);
        }
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        tracing::info!(device = device_id, name = %device_name, "oneAPI backend initialized");
        Ok(Self {
            lib,
            ctx: Mutex::new(ctx),
            device_id,
            device_name,
        })
    }

    fn ctx(&self) -> u64 {
        *self.ctx.lock().unwrap()
    }
}

impl ComputeBackend for OneApiBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::OneApi
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
        let mut ptr = 0u64;

        // Integrated GPUs have no dedicated VRAM. Prefer OpenCL-style shared
        // virtual memory through the shim when it is available; allocation
        // failures (or a shim that does not export the symbol) fall back to the
        // ordinary allocation below.
        if crate::dispatch::is_integrated(&self.device_name) {
            let svm_symbols: [&[u8]; 2] = [b"nve_oneapi_svm_alloc", b"nve_oneapi_alloc_svm"];
            for symbol in svm_symbols {
                let svm_alloc: Result<
                    Symbol<unsafe extern "C" fn(u64, usize, *mut u64) -> i32>,
                    _,
                > = unsafe { self.lib.get(symbol) };
                if let Ok(svm_alloc) = svm_alloc {
                    let result = unsafe { svm_alloc(self.ctx(), bytes, &mut ptr) };
                    if result == 0 {
                        tracing::debug!(
                            device = %self.device_name,
                            "using oneAPI shared virtual memory for integrated device"
                        );
                        return Ok(DmaBuf::oneapi_shared(
                            ptr as *mut u8,
                            bytes,
                            self.device_id,
                            self.ctx(),
                        ));
                    }
                    tracing::warn!(
                        device = %self.device_name,
                        error = result,
                        "oneAPI SVM allocation failed; falling back to nve_oneapi_alloc"
                    );
                    ptr = 0;
                }
            }
        }

        let alloc_fn: Symbol<unsafe extern "C" fn(u64, usize, *mut u64) -> i32> =
            unsafe { self.lib.get(b"nve_oneapi_alloc") }?;
        let result = unsafe { alloc_fn(self.ctx(), bytes, &mut ptr) };
        if result != 0 {
            anyhow::bail!("oneAPI alloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(host.len() <= device.len(), "H2D copy exceeds buffer length");
        // SVM may be coarse-grained, so keep using the shim copy helper (it
        // performs any map/coherence work). Prefer an SVM-specific symbol when
        // one is exported; a shared pointer must not be treated as a plain
        // host memcpy unless the shim says it is fine-grained.
        let copy_symbol: &[u8] = if device.is_shared() {
            b"nve_oneapi_svm_copy_h2d"
        } else {
            b"nve_oneapi_copy_h2d"
        };
        let copy_fn: Symbol<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32> =
            match unsafe {
                self.lib
                    .get::<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32>(copy_symbol)
            } {
                Ok(f) => f,
                Err(_) if device.is_shared() => unsafe {
                    self.lib
                        .get::<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32>(
                            b"nve_oneapi_copy_h2d",
                        )
                }?,
                Err(e) => return Err(e.into()),
            };
        let result = unsafe { copy_fn(self.ctx(), device.as_ptr() as u64, host.as_ptr(), host.len()) };
        if result != 0 {
            anyhow::bail!("oneAPI copy H2D failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(host.len() <= device.len(), "D2H copy exceeds buffer length");
        // See copy_h2d: SVM copies stay with the shim so coarse-grained
        // mappings remain correct; the copy itself is never skipped.
        let copy_symbol: &[u8] = if device.is_shared() {
            b"nve_oneapi_svm_copy_d2h"
        } else {
            b"nve_oneapi_copy_d2h"
        };
        let copy_fn: Symbol<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32> =
            match unsafe {
                self.lib
                    .get::<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32>(copy_symbol)
            } {
                Ok(f) => f,
                Err(_) if device.is_shared() => unsafe {
                    self.lib
                        .get::<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32>(
                            b"nve_oneapi_copy_d2h",
                        )
                }?,
                Err(e) => return Err(e.into()),
            };
        let result = unsafe { copy_fn(self.ctx(), host.as_mut_ptr(), device.as_ptr() as u64, host.len()) };
        if result != 0 {
            anyhow::bail!("oneAPI copy D2H failed with error {}", result);
        }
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
        let gemm_fn: Symbol<
            unsafe extern "C" fn(u64, i32, i32, i32, u64, u64, u64) -> i32,
        > = unsafe { self.lib.get(b"nve_oneapi_gemm_f32") }?;
        let result = unsafe {
            gemm_fn(
                self.ctx(),
                m as i32,
                n as i32,
                k as i32,
                a.as_ptr() as u64,
                b.as_ptr() as u64,
                c.as_ptr() as u64,
            )
        };
        if result != 0 {
            anyhow::bail!("oneAPI GEMM failed with error {}", result);
        }
        Ok(())
    }

    fn rms_norm_f32(
        &self,
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()> {
        // Host fallback (device-native kernels are CUDA-only for now).
        let nbytes = len.saturating_mul(4).min(input.len());
        let mut in_bytes = vec![0u8; nbytes];
        self.copy_d2h(input, &mut in_bytes)?;
        let mut w_bytes = vec![0u8; weight.len()];
        self.copy_d2h(weight, &mut w_bytes)?;
        let mut x = bytes_to_f32(&in_bytes);
        let w = bytes_to_f32(&w_bytes);
        let dim = if w.is_empty() { x.len() } else { w.len().min(x.len()) };
        if dim > 0 {
            for row in 0..(x.len() / dim) {
                novium_virt_kernels::rmsnorm_inplace(&mut x[row * dim..(row + 1) * dim], &w, eps);
            }
        }
        self.copy_h2d(&f32_to_bytes(&x), output)
    }

    fn rope_f32(
        &self,
        input: &DmaBuf,
        pos: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<()> {
        // Host fallback (device-native kernels are CUDA-only for now).
        let mut bytes = vec![0u8; input.len()];
        self.copy_d2h(input, &mut bytes)?;
        let mut x = bytes_to_f32(&bytes);
        novium_virt_kernels::rope_inplace(&mut x, head_dim, pos, theta);
        self.copy_h2d(&f32_to_bytes(&x), input)
    }

    fn silu_mul_f32(
        &self,
        gate: &DmaBuf,
        up: &DmaBuf,
        output: &DmaBuf,
        len: usize,
    ) -> Result<()> {
        // Host fallback (device-native kernels are CUDA-only for now).
        let gb = len.saturating_mul(4).min(gate.len());
        let ub = len.saturating_mul(4).min(up.len());
        let mut g_bytes = vec![0u8; gb];
        let mut u_bytes = vec![0u8; ub];
        self.copy_d2h(gate, &mut g_bytes)?;
        self.copy_d2h(up, &mut u_bytes)?;
        let g = bytes_to_f32(&g_bytes);
        let u = bytes_to_f32(&u_bytes);
        let n = len.min(g.len()).min(u.len());
        let mut out = vec![0.0f32; n];
        novium_virt_kernels::silu_mul_into(&mut out, &g[..n], &u[..n]);
        self.copy_h2d(&f32_to_bytes(&out), output)
    }

    fn synchronize(&self) -> Result<()> {
        let sync_fn: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"nve_oneapi_synchronize") }?;
        let result = unsafe { sync_fn(self.ctx()) };
        if result != 0 {
            anyhow::bail!("oneAPI synchronize failed with error {}", result);
        }
        Ok(())
    }
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn f32_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn oneapi_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "novium_oneapi.dll"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "libnovium_oneapi.so"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oneapi_backend_creation() {
        let backend = OneApiBackend::new(0);
        match backend {
            Ok(b) => {
                assert_eq!(b.backend_type(), BackendType::OneApi);
            }
            Err(e) => {
                println!("oneAPI not available in this environment: {}", e);
            }
        }
    }
}
