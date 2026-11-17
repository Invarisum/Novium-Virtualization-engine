//! ROCm backend via dynamic loading of libamdhip64.so.
//! Uses HIP API (CUDA-like) with rocBLAS for GEMM.
//!
//! Device-native fused kernels (rms_norm / RoPE / SiLU-mul) are CUDA-only for
//! now — `cuda.rs` embeds PTX JIT kernels. This backend implements those ops
//! with an equivalent host fallback (D2H -> CPU kernels -> H2D) so they are
//! never silent no-ops.
//!
//! Shared-memory semantics: integrated AMD APUs (name matched by
//! [`crate::dispatch::is_integrated`]) have no private VRAM, so `alloc` prefers
//! `hipMallocManaged` — one pointer valid on both host and device, backed by
//! system RAM. The symbol/allocation is optional and falls back to `hipMalloc`
//! on failure. Managed buffers are freed with `hipFree` (see `DmaBuf::drop`)
//! and their copies go through a synchronising host memcpy, which is correct
//! for shared pointers even though no explicit H2D/D2H transfer is issued.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{Context, Result};
use libloading::{Library, Symbol};
use std::sync::Mutex;

pub struct RocmBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
}

unsafe impl Send for RocmBackend {}
unsafe impl Sync for RocmBackend {}

impl RocmBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        let lib = unsafe { Library::new(rocm_lib_name()) }
            .context("ROCm library not found — is the ROCm driver installed?")?;

        let hip_init: Symbol<unsafe extern "C" fn(u32) -> i32> =
            unsafe { lib.get(b"hipInit") }?;
        let result = unsafe { hip_init(0) };
        if result != 0 {
            anyhow::bail!("hipInit failed with error {}", result);
        }

        let hip_device_get: Symbol<unsafe extern "C" fn(*mut i32, i32) -> i32> =
            unsafe { lib.get(b"hipDeviceGet") }?;
        let mut dev = 0i32;
        let result = unsafe { hip_device_get(&mut dev, device_id) };
        if result != 0 {
            anyhow::bail!("hipDeviceGet({}) failed with error {}", device_id, result);
        }

        let hip_device_get_name: Symbol<unsafe extern "C" fn(*mut i8, i32, i32) -> i32> =
            unsafe { lib.get(b"hipDeviceGetName") }?;
        let mut name_buf = vec![0i8; 256];
        let result = unsafe { hip_device_get_name(name_buf.as_mut_ptr(), 256, dev) };
        if result != 0 {
            anyhow::bail!("hipDeviceGetName failed with error {}", result);
        }
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        let hip_ctx_create: Symbol<unsafe extern "C" fn(*mut u64, u32, i32) -> i32> =
            unsafe { lib.get(b"hipCtxCreate") }?;
        let mut ctx = 0u64;
        let result = unsafe { hip_ctx_create(&mut ctx, 0, dev) };
        if result != 0 {
            anyhow::bail!("hipCtxCreate failed with error {}", result);
        }

        tracing::info!(device = device_id, name = %device_name, "ROCm backend initialized");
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

impl ComputeBackend for RocmBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::Rocm
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
        let mut ptr = 0u64;

        // Integrated AMD APUs share system RAM with the host. Prefer HIP
        // managed memory (one host/device pointer) when the driver exports it
        // and the allocation succeeds; otherwise use the ordinary hipMalloc.
        if crate::dispatch::is_integrated(&self.device_name) {
            let managed: Result<Symbol<unsafe extern "C" fn(*mut u64, usize, u32) -> i32>, _> =
                unsafe { self.lib.get(b"hipMallocManaged") };
            if let Ok(hip_malloc_managed) = managed {
                // hipMemAttachGlobal (1): accessible from every device.
                let result = unsafe { hip_malloc_managed(&mut ptr, bytes, 1) };
                if result == 0 {
                    tracing::debug!(
                        device = %self.device_name,
                        "using HIP managed memory for integrated device"
                    );
                    return Ok(DmaBuf::hip_managed(ptr as *mut u8, bytes, self.device_id));
                }
                tracing::warn!(
                    device = %self.device_name,
                    error = result,
                    "hipMallocManaged failed; falling back to hipMalloc"
                );
                ptr = 0;
            }
        }

        let hip_malloc: Symbol<unsafe extern "C" fn(*mut u64, usize) -> i32> =
            unsafe { self.lib.get(b"hipMalloc") }?;
        let result = unsafe { hip_malloc(&mut ptr, bytes) };
        if result != 0 {
            anyhow::bail!("hipMalloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        if device.is_shared() {
            // Managed memory is host-addressable. Synchronise first so the
            // write cannot race queued kernels, then copy into the shared
            // pointer directly; no explicit H2D DMA is needed (or correct to
            // assume on every managed-memory implementation).
            if host.is_empty() {
                return Ok(());
            }
            anyhow::ensure!(host.len() <= device.len(), "H2D copy exceeds shared buffer length");
            self.synchronize()?;
            unsafe {
                std::ptr::copy_nonoverlapping(host.as_ptr(), device.as_ptr() as *mut u8, host.len());
            }
            return Ok(());
        }
        let hip_memcpy_h2d: Symbol<unsafe extern "C" fn(u64, *const u8, usize, i32) -> i32> =
            unsafe { self.lib.get(b"hipMemcpyHtoD") }?;
        let result = unsafe {
            hip_memcpy_h2d(device.as_ptr() as u64, host.as_ptr(), host.len(), 0)
        };
        if result != 0 {
            anyhow::bail!("hipMemcpyHtoD failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        if device.is_shared() {
            // Synchronise and read the shared pointer. This is a real copy, so
            // host code always sees the latest device results.
            if host.is_empty() {
                return Ok(());
            }
            anyhow::ensure!(host.len() <= device.len(), "D2H copy exceeds shared buffer length");
            self.synchronize()?;
            unsafe {
                std::ptr::copy_nonoverlapping(device.as_ptr(), host.as_mut_ptr(), host.len());
            }
            return Ok(());
        }
        let hip_memcpy_d2h: Symbol<unsafe extern "C" fn(*mut u8, u64, usize, i32) -> i32> =
            unsafe { self.lib.get(b"hipMemcpyDtoH") }?;
        let result = unsafe {
            hip_memcpy_d2h(host.as_mut_ptr(), device.as_ptr() as u64, host.len(), 0)
        };
        if result != 0 {
            anyhow::bail!("hipMemcpyDtoH failed with error {}", result);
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
        let rocmblas = unsafe { Library::new(rocmblas_lib_name()) };
        let rocmblas = match rocmblas {
            Ok(lib) => lib,
            Err(_) => {
                tracing::warn!("rocBLAS not available, falling back to naive GEMM");
                return self.naive_gemm_f32(m, n, k, a, b, c);
            }
        };
        let sgemm: Symbol<
            unsafe extern "C" fn(
                *const std::ffi::c_void,
                u32,
                u32,
                i32,
                i32,
                i32,
                *const f32,
                *const f32,
                i32,
                *const f32,
                i32,
                *const f32,
                *mut f32,
                i32,
            ) -> i32,
        > = unsafe { rocmblas.get(b"rocblas_sgemm") }?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let result = unsafe {
            sgemm(
                std::ptr::null(),
                0,
                0,
                m as i32,
                n as i32,
                k as i32,
                &alpha,
                a.as_ptr() as *const f32,
                m as i32,
                b.as_ptr() as *const f32,
                k as i32,
                &beta,
                c.as_ptr() as *mut f32,
                m as i32,
            )
        };
        if result != 0 {
            anyhow::bail!("rocblas_sgemm failed with error {}", result);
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
        let hip_ctx_synchronize: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"hipCtxSynchronize") }?;
        let result = unsafe { hip_ctx_synchronize(self.ctx()) };
        if result != 0 {
            anyhow::bail!("hipCtxSynchronize failed with error {}", result);
        }
        Ok(())
    }
}

impl RocmBackend {
    fn naive_gemm_f32(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &DmaBuf,
        b: &DmaBuf,
        c: &DmaBuf,
    ) -> Result<()> {
        let mut a_host = vec![0u8; a.len()];
        let mut b_host = vec![0u8; b.len()];
        self.copy_d2h(a, &mut a_host)?;
        self.copy_d2h(b, &mut b_host)?;
        let a_f32: Vec<f32> = a_host.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let b_f32: Vec<f32> = b_host.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut c_f32 = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a_f32[i * k + kk] * b_f32[kk * n + j];
                }
                c_f32[i * n + j] = acc;
            }
        }
        let c_bytes: Vec<u8> = c_f32.iter().flat_map(|&f| f.to_le_bytes()).collect();
        self.copy_h2d(&c_bytes, c)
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

fn rocm_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "amdhip64.dll"
    }
    #[cfg(target_os = "linux")]
    {
        "libamdhip64.so.6"
    }
    #[cfg(target_os = "macos")]
    {
        "libamdhip64.dylib"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "libamdhip64.so"
    }
}

fn rocmblas_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "rocblas.dll"
    }
    #[cfg(target_os = "linux")]
    {
        "librocblas.so.2"
    }
    #[cfg(target_os = "macos")]
    {
        "librocblas.dylib"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "librocblas.so"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rocm_backend_creation() {
        let backend = RocmBackend::new(0);
        match backend {
            Ok(b) => {
                assert_eq!(b.backend_type(), BackendType::Rocm);
                assert!(!b.device_name().is_empty());
            }
            Err(e) => {
                println!("ROCm not available in this environment: {}", e);
            }
        }
    }
}
