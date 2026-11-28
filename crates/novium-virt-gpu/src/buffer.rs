//! Device buffer (DmaBuf): typed wrapper over GPU device memory.
//!
//! A buffer remembers which runtime allocated it so `Drop` calls the matching
//! deallocator (CUDA, HIP or the oneAPI shim). Shared/managed allocations are
//! flagged with [`DmaMemKind::is_shared`] so backends can handle host/device
//! copies over shared pointers correctly.

/// Which runtime owns a `DmaBuf` allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmaMemKind {
    /// Legacy device allocation created by [`DmaBuf::new`]. Freed with
    /// `cuMemFree_v2` for backwards compatibility.
    Device,
    /// CUDA unified/managed memory (`cuMemAllocManaged`).
    CudaManaged,
    /// HIP managed memory (`hipMallocManaged`).
    HipManaged,
    /// oneAPI / OpenCL shared virtual memory allocated through the shim.
    OneApiShared,
    /// Non-owning view of another allocation (e.g. one expert slice).
    /// Never freed by `Drop`.
    View,
}

impl DmaMemKind {
    /// Whether this allocation lives in memory shared with the host CPU.
    pub fn is_shared(self) -> bool {
        matches!(
            self,
            Self::CudaManaged | Self::HipManaged | Self::OneApiShared
        )
    }
}

pub struct DmaBuf {
    ptr: *mut u8,
    len: usize,
    device_id: i32,
    kind: DmaMemKind,
    /// Opaque backend context, needed by the oneAPI shim's SVM free function.
    owner_ctx: u64,
}

unsafe impl Send for DmaBuf {}
unsafe impl Sync for DmaBuf {}

impl DmaBuf {
    /// Legacy constructor: the allocation is assumed to belong to CUDA.
    pub fn new(ptr: *mut u8, len: usize, device_id: i32) -> Self {
        Self::with_kind(ptr, len, device_id, DmaMemKind::Device, 0)
    }

    /// Construct a buffer with an explicit allocation kind and owning context.
    pub fn with_kind(
        ptr: *mut u8,
        len: usize,
        device_id: i32,
        kind: DmaMemKind,
        owner_ctx: u64,
    ) -> Self {
        Self {
            ptr,
            len,
            device_id,
            kind,
            owner_ctx,
        }
    }

    /// CUDA unified/managed memory (host and device share one pointer).
    pub fn cuda_managed(ptr: *mut u8, len: usize, device_id: i32) -> Self {
        Self::with_kind(ptr, len, device_id, DmaMemKind::CudaManaged, 0)
    }

    /// HIP managed memory from `hipMallocManaged` (shared host/device pointer).
    pub fn hip_managed(ptr: *mut u8, len: usize, device_id: i32) -> Self {
        Self::with_kind(ptr, len, device_id, DmaMemKind::HipManaged, 0)
    }

    /// oneAPI / OpenCL SVM shared buffer, owned by the given shim context.
    pub fn oneapi_shared(ptr: *mut u8, len: usize, device_id: i32, owner_ctx: u64) -> Self {
        Self::with_kind(ptr, len, device_id, DmaMemKind::OneApiShared, owner_ctx)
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

    /// Allocation kind, used to pick the correct deallocator and copy path.
    pub fn kind(&self) -> DmaMemKind {
        self.kind
    }

    /// Whether the pointer is shared between host and device (managed memory).
    pub fn is_shared(&self) -> bool {
        self.kind.is_shared()
    }

    pub fn slice(&self, offset: usize, len: usize) -> &[u8] {
        assert!(offset + len <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len) }
    }
}

/// A clone is a non-owning view onto the same allocation. This lets the v2
/// engine hand buffers to device calls without fighting the borrow checker;
/// the original `DmaBuf` remains the sole owner and frees the allocation.
impl Clone for DmaBuf {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
            device_id: self.device_id,
            kind: DmaMemKind::View,
            owner_ctx: self.owner_ctx,
        }
    }
}

impl DmaBuf {
    /// Non-owning view starting at `offset` bytes into this allocation.
    pub fn view(&self, offset: usize, len: usize) -> Result<Self, &'static str> {
        if offset + len > self.len {
            return Err("DmaBuf view out of range");
        }
        Ok(Self {
            ptr: unsafe { self.ptr.add(offset) },
            len,
            device_id: self.device_id,
            kind: DmaMemKind::View,
            owner_ctx: self.owner_ctx,
        })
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
            match self.kind {
                // cuMemAllocManaged memory is also released with cuMemFree_v2.
                DmaMemKind::Device | DmaMemKind::CudaManaged => {
                    if let Ok(lib) = libloading::Library::new(cuda_lib_name()) {
                        if let Ok(free) =
                            lib.get::<unsafe extern "C" fn(u64) -> i32>(b"cuMemFree_v2")
                        {
                            let _ = free(ptr as u64);
                        }
                    }
                }
                // A hipMallocManaged pointer must be released with hipFree;
                // calling cuMemFree_v2 on it would be invalid.
                DmaMemKind::HipManaged => {
                    if let Ok(lib) = libloading::Library::new(hip_lib_name()) {
                        if let Ok(free) = lib.get::<unsafe extern "C" fn(u64) -> i32>(b"hipFree") {
                            let _ = free(ptr as u64);
                        }
                    }
                }
                // SVM must be released by the shim that allocated it. Never
                // fall back to cuMemFree_v2 for a pointer we do not own.
                DmaMemKind::View => {}
                DmaMemKind::OneApiShared => {
                    if let Ok(lib) = libloading::Library::new(oneapi_lib_name()) {
                        // Only SVM-specific symbols are tried: calling a
                        // device-free entry point with an SVM pointer (or with
                        // a guessed ABI) would be unsafe.
                        let symbols: [&[u8]; 2] = [b"nve_oneapi_svm_free", b"nve_oneapi_free_svm"];
                        for symbol in symbols {
                            if let Ok(free) =
                                lib.get::<unsafe extern "C" fn(u64, u64) -> i32>(symbol)
                            {
                                let _ = free(self.owner_ctx, ptr as u64);
                                return;
                            }
                        }
                        tracing::warn!(
                            "oneAPI SVM free symbol not exported; shared buffer not freed"
                        );
                    }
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

#[cfg(target_os = "windows")]
fn hip_lib_name() -> &'static str {
    "amdhip64.dll"
}
#[cfg(target_os = "linux")]
fn hip_lib_name() -> &'static str {
    "libamdhip64.so.6"
}
#[cfg(target_os = "macos")]
fn hip_lib_name() -> &'static str {
    "libamdhip64.dylib"
}
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
fn hip_lib_name() -> &'static str {
    "libamdhip64.so"
}

#[cfg(target_os = "windows")]
fn oneapi_lib_name() -> &'static str {
    "novium_oneapi.dll"
}
#[cfg(not(target_os = "windows"))]
fn oneapi_lib_name() -> &'static str {
    "libnovium_oneapi.so"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_kind_classification() {
        assert!(!DmaMemKind::Device.is_shared());
        assert!(DmaMemKind::CudaManaged.is_shared());
        assert!(DmaMemKind::HipManaged.is_shared());
        assert!(DmaMemKind::OneApiShared.is_shared());

        let buf = DmaBuf::hip_managed(std::ptr::null_mut(), 0, 0);
        assert!(buf.is_shared());
        assert_eq!(buf.kind(), DmaMemKind::HipManaged);
        assert_eq!(buf.device_id(), 0);
    }
}
