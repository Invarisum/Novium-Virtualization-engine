//! Apple Metal backend via dynamic loading.
//! Uses Metal framework + MPS for compute operations.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{Context, Result};
use libloading::{Library, Symbol};
use std::sync::Mutex;

pub struct MetalBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
}

unsafe impl Send for MetalBackend {}
unsafe impl Sync for MetalBackend {}

impl MetalBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        let lib = unsafe { Library::new(metal_lib_name()) }
            .context("Metal framework not found")?;

        let ctx_create: Symbol<unsafe extern "C" fn(*mut u64, i32) -> i32> =
            unsafe { lib.get(b"nve_metal_ctx_create") }?;
        let mut ctx = 0u64;
        let result = unsafe { ctx_create(&mut ctx, device_id) };
        if result != 0 {
            anyhow::bail!("Metal context creation failed with error {}", result);
        }

        let ctx_name: Symbol<unsafe extern "C" fn(u64, *mut i8, i32) -> i32> =
            unsafe { lib.get(b"nve_metal_device_name") }?;
        let mut name_buf = vec![0i8; 256];
        let result = unsafe { ctx_name(ctx, name_buf.as_mut_ptr(), 256) };
        if result != 0 {
            anyhow::bail!("Metal device name query failed with error {}", result);
        }
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        tracing::info!(device = device_id, name = %device_name, "Metal backend initialized");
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

impl ComputeBackend for MetalBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::Metal
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
        let alloc_fn: Symbol<unsafe extern "C" fn(u64, usize, *mut u64) -> i32> =
            unsafe { self.lib.get(b"nve_metal_alloc") }?;
        let mut ptr = 0u64;
        let result = unsafe { alloc_fn(self.ctx(), bytes, &mut ptr) };
        if result != 0 {
            anyhow::bail!("Metal alloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        let copy_fn: Symbol<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32> =
            unsafe { self.lib.get(b"nve_metal_copy_h2d") }?;
        let result = unsafe { copy_fn(self.ctx(), device.as_ptr() as u64, host.as_ptr(), host.len()) };
        if result != 0 {
            anyhow::bail!("Metal copy H2D failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        let copy_fn: Symbol<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32> =
            unsafe { self.lib.get(b"nve_metal_copy_d2h") }?;
        let result = unsafe { copy_fn(self.ctx(), host.as_mut_ptr(), device.as_ptr() as u64, host.len()) };
        if result != 0 {
            anyhow::bail!("Metal copy D2H failed with error {}", result);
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
        > = unsafe { self.lib.get(b"nve_metal_gemm_f32") }?;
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
            anyhow::bail!("Metal GEMM failed with error {}", result);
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
        tracing::warn!("rms_norm_f32 not yet implemented for Metal");
        Ok(())
    }

    fn rope_f32(
        &self,
        _input: &DmaBuf,
        _pos: usize,
        _head_dim: usize,
        _theta: f32,
    ) -> Result<()> {
        tracing::warn!("rope_f32 not yet implemented for Metal");
        Ok(())
    }

    fn silu_mul_f32(
        &self,
        _gate: &DmaBuf,
        _up: &DmaBuf,
        _output: &DmaBuf,
        _len: usize,
    ) -> Result<()> {
        tracing::warn!("silu_mul_f32 not yet implemented for Metal");
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        let sync_fn: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"nve_metal_synchronize") }?;
        let result = unsafe { sync_fn(self.ctx()) };
        if result != 0 {
            anyhow::bail!("Metal synchronize failed with error {}", result);
        }
        Ok(())
    }
}

fn metal_lib_name() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "libnovium_metal.dylib"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "libnovium_metal.dylib"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_backend_creation() {
        let backend = MetalBackend::new(0);
        match backend {
            Ok(b) => {
                assert_eq!(b.backend_type(), BackendType::Metal);
            }
            Err(e) => {
                println!("Metal not available in this environment: {}", e);
            }
        }
    }
}
