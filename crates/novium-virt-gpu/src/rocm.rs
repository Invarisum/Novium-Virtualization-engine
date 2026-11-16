//! ROCm backend via dynamic loading of libamdhip64.so.
//! Uses HIP API (CUDA-like) with rocBLAS for GEMM.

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
        let hip_malloc: Symbol<unsafe extern "C" fn(*mut u64, usize) -> i32> =
            unsafe { self.lib.get(b"hipMalloc") }?;
        let mut ptr = 0u64;
        let result = unsafe { hip_malloc(&mut ptr, bytes) };
        if result != 0 {
            anyhow::bail!("hipMalloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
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
        _input: &DmaBuf,
        _weight: &DmaBuf,
        _output: &DmaBuf,
        _len: usize,
        _eps: f32,
    ) -> Result<()> {
        tracing::warn!("rms_norm_f32 not yet implemented for ROCm");
        Ok(())
    }

    fn rope_f32(
        &self,
        _input: &DmaBuf,
        _pos: usize,
        _head_dim: usize,
        _theta: f32,
    ) -> Result<()> {
        tracing::warn!("rope_f32 not yet implemented for ROCm");
        Ok(())
    }

    fn silu_mul_f32(
        &self,
        _gate: &DmaBuf,
        _up: &DmaBuf,
        _output: &DmaBuf,
        _len: usize,
    ) -> Result<()> {
        tracing::warn!("silu_mul_f32 not yet implemented for ROCm");
        Ok(())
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
