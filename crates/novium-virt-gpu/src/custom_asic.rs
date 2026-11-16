//! Custom ASIC backend via vendor-provided shared library.
//! Vendors implement the nve_asic_* C ABI and register at runtime.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{Context, Result};
use libloading::{Library, Symbol};
use std::sync::Mutex;

pub struct CustomAsicBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
    vendor_id: String,
}

unsafe impl Send for CustomAsicBackend {}
unsafe impl Sync for CustomAsicBackend {}

impl CustomAsicBackend {
    pub fn new(device_id: i32, vendor_id: &str, lib_name: &str) -> Result<Self> {
        let lib = unsafe { Library::new(lib_name) }
            .context(format!("Custom ASIC library '{}' not found", lib_name))?;

        let ctx_create: Symbol<unsafe extern "C" fn(*mut u64, i32, *const i8) -> i32> =
            unsafe { lib.get(b"nve_asic_ctx_create") }?;
        let mut ctx = 0u64;
        let vendor_cstr = std::ffi::CString::new(vendor_id)?;
        let result = unsafe { ctx_create(&mut ctx, device_id, vendor_cstr.as_ptr()) };
        if result != 0 {
            anyhow::bail!("ASIC context creation failed with error {}", result);
        }

        let ctx_name: Symbol<unsafe extern "C" fn(u64, *mut i8, i32) -> i32> =
            unsafe { lib.get(b"nve_asic_device_name") }?;
        let mut name_buf = vec![0i8; 256];
        let result = unsafe { ctx_name(ctx, name_buf.as_mut_ptr(), 256) };
        if result != 0 {
            anyhow::bail!("ASIC device name query failed with error {}", result);
        }
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        tracing::info!(
            device = device_id,
            vendor = vendor_id,
            name = %device_name,
            "Custom ASIC backend initialized"
        );
        Ok(Self {
            lib,
            ctx: Mutex::new(ctx),
            device_id,
            device_name,
            vendor_id: vendor_id.to_string(),
        })
    }

    pub fn vendor_id(&self) -> &str {
        &self.vendor_id
    }

    fn ctx(&self) -> u64 {
        *self.ctx.lock().unwrap()
    }
}

impl ComputeBackend for CustomAsicBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::CustomAsic
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
        let alloc_fn: Symbol<unsafe extern "C" fn(u64, usize, *mut u64) -> i32> =
            unsafe { self.lib.get(b"nve_asic_alloc") }?;
        let mut ptr = 0u64;
        let result = unsafe { alloc_fn(self.ctx(), bytes, &mut ptr) };
        if result != 0 {
            anyhow::bail!("ASIC alloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        let copy_fn: Symbol<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32> =
            unsafe { self.lib.get(b"nve_asic_copy_h2d") }?;
        let result = unsafe { copy_fn(self.ctx(), device.as_ptr() as u64, host.as_ptr(), host.len()) };
        if result != 0 {
            anyhow::bail!("ASIC copy H2D failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        let copy_fn: Symbol<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32> =
            unsafe { self.lib.get(b"nve_asic_copy_d2h") }?;
        let result = unsafe { copy_fn(self.ctx(), host.as_mut_ptr(), device.as_ptr() as u64, host.len()) };
        if result != 0 {
            anyhow::bail!("ASIC copy D2H failed with error {}", result);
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
        > = unsafe { self.lib.get(b"nve_asic_gemm_f32") }?;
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
            anyhow::bail!("ASIC GEMM failed with error {}", result);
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
        tracing::warn!("rms_norm_f32 not yet implemented for custom ASIC");
        Ok(())
    }

    fn rope_f32(
        &self,
        _input: &DmaBuf,
        _pos: usize,
        _head_dim: usize,
        _theta: f32,
    ) -> Result<()> {
        tracing::warn!("rope_f32 not yet implemented for custom ASIC");
        Ok(())
    }

    fn silu_mul_f32(
        &self,
        _gate: &DmaBuf,
        _up: &DmaBuf,
        _output: &DmaBuf,
        _len: usize,
    ) -> Result<()> {
        tracing::warn!("silu_mul_f32 not yet implemented for custom ASIC");
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        let sync_fn: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"nve_asic_synchronize") }?;
        let result = unsafe { sync_fn(self.ctx()) };
        if result != 0 {
            anyhow::bail!("ASIC synchronize failed with error {}", result);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_custom_asic_backend_creation() {
        let backend = CustomAsicBackend::new(0, "test_vendor", "libtest_asic.so");
        assert!(backend.is_err());
    }
}
