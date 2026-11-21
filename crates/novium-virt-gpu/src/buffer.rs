//! Device buffer (DmaBuf): typed wrapper over NVIDIA CUDA device memory.
//!
//! Buffers are allocated either with `cuMemAlloc_v2` (dedicated VRAM) or
//! `cuMemAllocManaged` (unified memory shared with the host). `Drop` releases
//! them through the CUDA driver loaded at runtime.

/// Which CUDA allocation backs a `DmaBuf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaMemKind {
    /// Dedicated VRAM allocated with `cuMemAlloc_v2`.
    Device,
    /// CUDA unified/managed memory (`cuMemAllocManaged`).
    CudaManaged,
}

impl DmaMemKind {
    /// Whether this allocation lives in memory shared with the host CPU.
    pub fn is_shared(self) -> bool {
        matches!(self, Self::CudaManaged)
    }
}

pub struct DmaBuf {
    ptr: *mut u8,
    len: usize,
    device_id: i32,
    kind: DmaMemKind,
}

unsafe impl Send for DmaBuf {}
unsafe impl Sync for DmaBuf {}

impl DmaBuf {
    /// Dedicated device allocation (legacy constructor).
    pub fn new(ptr: *mut u8, len: usize, device_id: i32) -> Self {
        Self::with_kind(ptr, len, device_id, DmaMemKind::Device)
    }

    pub fn with_kind(ptr: *mut u8, len: usize, device_id: i32, kind: DmaMemKind) -> Self {
        Self {
            ptr,
            len,
            device_id,
            kind,
        }
    }

    /// CUDA unified/managed memory (host and device share one pointer).
    pub fn cuda_managed(ptr: *mut u8, len: usize, device_id: i32) -> Self {
        Self::with_kind(ptr, len, device_id, DmaMemKind::CudaManaged)
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn kind(&self) -> DmaMemKind {
        self.kind
    }

    pub fn is_shared(&self) -> bool {
        self.kind.is_shared()
    }

    pub fn slice(&self, offset: usize, len: usize) -> &[u8] {
        assert!(offset + len <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len) }
    }
}

impl Drop for DmaBuf {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        unsafe {
            let ptr = self.ptr;
            self.ptr = std::ptr::null_mut();
            self.len = 0;
            // cuMemAllocManaged memory is also released with cuMemFree_v2.
            if let Ok(lib) = libloading::Library::new(cuda_lib_name()) {
                if let Ok(free) = lib.get::<unsafe extern "C" fn(u64) -> i32>(b"cuMemFree_v2") {
                    let _ = free(ptr as u64);
                }
            }
        }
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
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        "libcuda.so"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn managed_kind_is_shared() {
        assert!(DmaMemKind::CudaManaged.is_shared());
        assert!(!DmaMemKind::Device.is_shared());
        // No device calls: null pointer is not freed.
        let buf = DmaBuf::cuda_managed(std::ptr::null_mut(), 0, 0);
        assert!(buf.is_shared());
        assert_eq!(buf.kind(), DmaMemKind::CudaManaged);
    }
}
