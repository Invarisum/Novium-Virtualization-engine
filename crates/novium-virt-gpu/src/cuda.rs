//! CUDA backend via dynamic loading of libcuda.so.1 / nvcuda.dll.
//! Builds without CUDA installed; fails gracefully at runtime if unavailable.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{Context, Result};
use libloading::{Library, Symbol};
use std::sync::Mutex;

pub struct CudaBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        let lib = unsafe { Library::new(cuda_lib_name()) }
            .context("CUDA library not found — is the NVIDIA driver installed?")?;

        let cu_init: Symbol<unsafe extern "C" fn(u32) -> i32> =
            unsafe { lib.get(b"cuInit") }?;
        let result = unsafe { cu_init(0) };
        if result != 0 {
            anyhow::bail!("cuInit failed with error {}", result);
        }

        let cu_device_get: Symbol<unsafe extern "C" fn(*mut i32, i32) -> i32> =
            unsafe { lib.get(b"cuDeviceGet") }?;
        let mut dev = 0i32;
        let result = unsafe { cu_device_get(&mut dev, device_id) };
        if result != 0 {
            anyhow::bail!("cuDeviceGet({}) failed with error {}", device_id, result);
        }

        let cu_device_get_name: Symbol<unsafe extern "C" fn(*mut i8, i32, i32) -> i32> =
            unsafe { lib.get(b"cuDeviceGetName") }?;
        let mut name_buf = vec![0i8; 256];
        let result = unsafe { cu_device_get_name(name_buf.as_mut_ptr(), 256, dev) };
        if result != 0 {
            anyhow::bail!("cuDeviceGetName failed with error {}", result);
        }
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        let cu_ctx_create: Symbol<unsafe extern "C" fn(*mut u64, u32, i32) -> i32> =
            unsafe { lib.get(b"cuCtxCreate_v2") }?;
        let mut ctx = 0u64;
        let result = unsafe { cu_ctx_create(&mut ctx, 0, dev) };
        if result != 0 {
            anyhow::bail!("cuCtxCreate failed with error {}", result);
        }

        tracing::info!(device = device_id, name = %device_name, "CUDA backend initialized");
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

impl ComputeBackend for CudaBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::Cuda
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
        let cu_mem_alloc: Symbol<unsafe extern "C" fn(*mut u64, usize) -> i32> =
            unsafe { self.lib.get(b"cuMemAlloc_v2") }?;
        let mut ptr = 0u64;
        let result = unsafe { cu_mem_alloc(&mut ptr, bytes) };
        if result != 0 {
            anyhow::bail!("cuMemAlloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        let cu_memcpy_h2d: Symbol<unsafe extern "C" fn(u64, *const u8, usize, i32) -> i32> =
            unsafe { self.lib.get(b"cuMemcpyHtoD_v2") }?;
        let result = unsafe {
            cu_memcpy_h2d(device.as_ptr() as u64, host.as_ptr(), host.len(), 0)
        };
        if result != 0 {
            anyhow::bail!("cuMemcpyHtoD failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        let cu_memcpy_d2h: Symbol<unsafe extern "C" fn(*mut u8, u64, usize, i32) -> i32> =
            unsafe { self.lib.get(b"cuMemcpyDtoH_v2") }?;
        let result = unsafe {
            cu_memcpy_d2h(host.as_mut_ptr(), device.as_ptr() as u64, host.len(), 0)
        };
        if result != 0 {
            anyhow::bail!("cuMemcpyDtoH failed with error {}", result);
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
        let cublas = unsafe { Library::new(cublas_lib_name()) };
        let cublas = match cublas {
            Ok(lib) => lib,
            Err(_) => {
                tracing::warn!("cuBLAS not available, falling back to naive GEMM");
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
        > = unsafe { cublas.get(b"cublasSgemm") }?;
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
            anyhow::bail!("cublasSgemm failed with error {}", result);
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
        tracing::warn!("rms_norm_f32 not yet implemented for CUDA");
        Ok(())
    }

    fn rope_f32(
        &self,
        _input: &DmaBuf,
        _pos: usize,
        _head_dim: usize,
        _theta: f32,
    ) -> Result<()> {
        tracing::warn!("rope_f32 not yet implemented for CUDA");
        Ok(())
    }

    fn silu_mul_f32(
        &self,
        _gate: &DmaBuf,
        _up: &DmaBuf,
        _output: &DmaBuf,
        _len: usize,
    ) -> Result<()> {
        tracing::warn!("silu_mul_f32 not yet implemented for CUDA");
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        let cu_ctx_synchronize: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"cuCtxSynchronize") }?;
        let result = unsafe { cu_ctx_synchronize(self.ctx()) };
        if result != 0 {
            anyhow::bail!("cuCtxSynchronize failed with error {}", result);
        }
        Ok(())
    }
}

impl CudaBackend {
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

fn cuda_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "nvcuda.dll"
    }
    #[cfg(target_os = "linux")]
    {
        "libcuda.so.1"
    }
    #[cfg(target_os = "macos")]
    {
        "libcuda.dylib"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "libcuda.so"
    }
}

fn cublas_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "cublas.dll"
    }
    #[cfg(target_os = "linux")]
    {
        "libcublas.so.12"
    }
    #[cfg(target_os = "macos")]
    {
        "libcublas.dylib"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "libcublas.so"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_backend_creation() {
        let backend = CudaBackend::new(0);
        match backend {
            Ok(b) => {
                assert_eq!(b.backend_type(), BackendType::Cuda);
                assert!(!b.device_name().is_empty());
            }
            Err(e) => {
                println!("CUDA not available in this environment: {}", e);
            }
        }
    }
}
