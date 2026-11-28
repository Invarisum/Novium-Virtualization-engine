//! Diagnostic: dynamic (libloading) CUDA alloc vs linked driver, used on Colab.
use libloading::{Library, Symbol};

fn main() {
    unsafe {
        let lib = Library::new("libcuda.so.1").unwrap();
        let init: Symbol<unsafe extern "C" fn(u32) -> i32> = lib.get(b"cuInit").unwrap();
        println!("init {}", init(0));
        let dg: Symbol<unsafe extern "C" fn(*mut i32, i32) -> i32> =
            lib.get(b"cuDeviceGet").unwrap();
        let mut d = 0i32;
        println!("dev {}", dg(&mut d, 0));
        let ga: Symbol<unsafe extern "C" fn(*mut i32, i32, i32) -> i32> =
            lib.get(b"cuDeviceGetAttribute").unwrap();
        let mut v = 0i32;
        println!("attr {} value {}", ga(&mut v, 75, d), v);
        let mut v2 = 0i32;
        println!("attr2 {} value {}", ga(&mut v2, 76, d), v2);
        let cc: Symbol<unsafe extern "C" fn(*mut u64, u32, i32) -> i32> =
            lib.get(b"cuCtxCreate_v2").unwrap();
        let mut c = 0u64;
        println!("ctx {}", cc(&mut c, 0, d));
        if let Ok(rt) = Library::new("libcudart.so") {
            let sd: Symbol<unsafe extern "C" fn(i32) -> i32> =
                rt.get(b"cudaSetDevice").unwrap();
            println!("cudaSetDevice {}", sd(0));
        }
        let al: Symbol<unsafe extern "C" fn(*mut u64, usize) -> i32> =
            lib.get(b"cuMemAlloc_v2").unwrap();
        let mut p = 0u64;
        println!("alloc_v2 {}", al(&mut p, 8192));
        let al2: Symbol<unsafe extern "C" fn(*mut u64, usize) -> i32> =
            lib.get(b"cuMemAlloc").unwrap();
        println!("alloc {}", al2(&mut p, 8192));
        if let Ok(ptx) = std::fs::read_to_string("/content/nve/kernels.ptx") {
            let ld: Symbol<unsafe extern "C" fn(*mut u64, *const std::ffi::c_void) -> i32> =
                lib.get(b"cuModuleLoadData").unwrap();
            let cs = std::ffi::CString::new(ptx).unwrap();
            let mut m = 0u64;
            println!("ptx_load {}", ld(&mut m, cs.as_ptr() as *const std::ffi::c_void));
        }
    }
}
