//! Device buffer (DmaBuf): typed wrapper over GPU device memory.



pub struct DmaBuf {
    ptr: *mut u8,
    len: usize,
    device_id: i32,
}

unsafe impl Send for DmaBuf {}
unsafe impl Sync for DmaBuf {}

impl DmaBuf {
    pub fn new(ptr: *mut u8, len: usize, device_id: i32) -> Self {
        Self { ptr, len, device_id }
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

    pub fn slice(&self, offset: usize, len: usize) -> &[u8] {
        assert!(offset + len <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len) }
    }
}

impl Drop for DmaBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let ptr = self.ptr;
                self.ptr = std::ptr::null_mut();
                self.len = 0;
                if let Ok(lib) = libloading::Library::new(cuda_lib_name()) {
                    if let Ok(cu_mem_free) =
                        lib.get::<unsafe extern "C" fn(u64) -> i32>(b"cuMemFree_v2")
                    {
                        let _ = cu_mem_free(ptr as u64);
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
    #[cfg(not(target_os = "windows"))]
    {
        "libcuda.so"
    }
}
