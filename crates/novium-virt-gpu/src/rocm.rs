//! ROCm backend via dynamic loading of libamdhip64.so / amdhip64.dll.
//! Uses HIP API (CUDA-like) with rocBLAS for GEMM.
//!
//! The fused ops (`rms_norm_f32`, `rope_f32`, `silu_mul_f32`) run as REAL
//! device-native kernels via runtime HIP compilation: at [`RocmBackend::new`]
//! this backend loads `libhiprtc.so` / `hiprtc64_*.dll`, compiles the embedded
//! HIP C++ source below into code objects (`hiprtcCreateProgram` ->
//! `hiprtcCompileProgram` -> `hiprtcGetCode`), loads them into the HIP runtime
//! (`hipModuleLoadData` -> `hipModuleGetFunction`) and caches the resulting
//! function handles in the backend struct. No `hipcc`/ROCm SDK is required at
//! build time. If any step fails (missing hiprtc, compile error, missing module
//! symbols or launch/sync error) the op logs a warning and runs the exact same
//! host kernels used by `novium-virt-kernels` (D2H -> CPU -> H2D). These ops
//! never silently succeed without computing.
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
use std::ffi::{c_char, c_void, CString};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Embedded HIP C++ source. Compiled by hiprtc at backend construction time.
// Each kernel mirrors the corresponding novium-virt-kernels CPU function so
// the native and fallback paths produce the same results.
// ---------------------------------------------------------------------------

/// One thread per row. Two-pass: sum of squares, then `rsqrt`, then scale and
/// apply the (optional, implicit 1.0) weight. Trailing elements are copied
/// through by thread 0, matching the host fallback.
const HIP_RMS_NORM: &str = r#"
extern "C" __global__ void rms_norm_kernel(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* __restrict__ out,
    unsigned int n,
    unsigned int weight_len,
    unsigned int rows,
    unsigned int total,
    float eps)
{
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    const float* x = in + (unsigned long long)row * n;
    float* y = out + (unsigned long long)row * n;

    // Pass 1: sum of squares over the row.
    float ss = 0.0f;
    for (unsigned int i = 0; i < n; ++i) {
        float v = x[i];
        ss += v * v;
    }

    // inv = rsqrt(sum / n + eps) == 1.0 / sqrt(...) in rmsnorm_inplace.
    float inv = rsqrtf(ss / (float)n + eps);

    // Pass 2: out[i] = in[i] * inv * weight[i] (missing weight == 1.0).
    for (unsigned int i = 0; i < n; ++i) {
        float w = (i < weight_len) ? weight[i] : 1.0f;
        y[i] = x[i] * inv * w;
    }

    // Trailing elements (rows*n .. total) are copied by thread 0 so the
    // output layout matches the CPU fallback exactly.
    if (row == 0) {
        unsigned long long start = (unsigned long long)rows * n;
        for (unsigned long long i = start; i < total; ++i) {
            out[i] = in[i];
        }
    }
}
"#;

/// One thread per (token, pair): rotate adjacent pairs (i, i+1) by
/// `angle = pos * pow(theta, -i/head_dim)`, matching `rope_inplace`.
const HIP_ROPE: &str = r#"
extern "C" __global__ void rope_kernel(
    float* __restrict__ x,
    unsigned int head_dim,
    unsigned int pos,
    unsigned int pairs,
    float theta)
{
    unsigned int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;

    unsigned int i = pair * 2u;
    unsigned int freq_i = i % head_dim;
    float freq = powf(theta, -(float)freq_i / (float)head_dim);
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    float x0 = x[i];
    float x1 = x[i + 1u];
    x[i]      = x0 * c - x1 * s;
    x[i + 1u] = x0 * s + x1 * c;
}
"#;

/// One thread per element: `out[i] = silu(gate[i]) * up[i]` where
/// `silu(z) = z / (1 + exp(-z))`, matching `silu_mul_into`.
const HIP_SILU_MUL: &str = r#"
extern "C" __global__ void silu_mul_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned int len)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;

    float g = gate[i];
    float silu = g / (1.0f + expf(-g));
    out[i] = silu * up[i];
}
"#;

// ---------------------------------------------------------------------------
// Dynamically-resolved HIP RTC and HIP module APIs. Function pointers are
// copied out of libloading::Symbol so no borrow of the Library is retained.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct HiprtcApi {
    create: unsafe extern "C" fn(
        *mut *mut c_void,     // hiprtcProgram* (out)
        *const c_char,        // source
        *const c_char,        // name
        i32,                  // numHeaders
        *const *const c_char, // headers
        *const *const c_char, // includeNames
    ) -> i32,
    compile: unsafe extern "C" fn(*mut c_void, i32, *const *const c_char) -> i32,
    get_code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> i32,
    get_code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32,
    destroy: unsafe extern "C" fn(*mut *mut c_void) -> i32,
    get_log_size: Option<unsafe extern "C" fn(*mut c_void, *mut usize) -> i32>,
    get_log: Option<unsafe extern "C" fn(*mut c_void, *mut c_char) -> i32>,
}

#[derive(Clone, Copy)]
struct HipModuleApi {
    load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32,
    get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32,
    unload: unsafe extern "C" fn(*mut c_void) -> i32,
}

/// A single cached device kernel: its loaded module and resolved function.
/// The module is kept loaded for the lifetime of the backend and unloaded in
/// `Drop`; the function handle is only valid while the module is loaded.
struct FusedKernel {
    module: *mut c_void,   // hipModule_t
    function: *mut c_void, // hipFunction_t
}

/// Cached native kernels. Each is independently `None` when that kernel could
/// not be compiled/loaded, so a single bad kernel does not disable the others.
struct FusedKernels {
    rms_norm: Option<FusedKernel>,
    rope: Option<FusedKernel>,
    silu_mul: Option<FusedKernel>,
}

pub struct RocmBackend {
    lib: Library, // HIP runtime (libamdhip64 / amdhip64)
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
    /// Native fused kernels, compiled and cached at construction time.
    /// Handles are raw pointers (not Send/Sync on their own); the surrounding
    /// `unsafe impl Send/Sync` is sound because HIP module handles are process
    /// globals and every launch synchronises on this backend's own context.
    fused: Option<FusedKernels>,
}

unsafe impl Send for RocmBackend {}
unsafe impl Sync for RocmBackend {}

impl RocmBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        // The HIP runtime is the already-required library. Try the canonical
        // name first (the one DmaBuf::drop uses to free managed buffers), then
        // versioned / alternate names.
        let lib =
            load_hip_runtime().context("ROCm library not found — is the ROCm driver installed?")?;

        let hip_init: Symbol<unsafe extern "C" fn(u32) -> i32> = unsafe { lib.get(b"hipInit") }?;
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

        let fused = init_fused_kernels(&lib);
        match &fused {
            Some(_) => tracing::info!(
                device = device_id,
                name = %device_name,
                "ROCm backend initialized (native fused kernels available)"
            ),
            None => tracing::info!(
                device = device_id,
                name = %device_name,
                "ROCm backend initialized (fused kernels will use host fallback)"
            ),
        }

        Ok(Self {
            lib,
            ctx: Mutex::new(ctx),
            device_id,
            device_name,
            fused,
        })
    }

    fn ctx(&self) -> u64 {
        *self.ctx.lock().unwrap()
    }

    /// Launch a cached device kernel and synchronise so launch errors surface
    /// to the caller. `params` holds one pointer per kernel argument (a pointer
    /// argument is represented by a pointer to the pointer *value*).
    unsafe fn launch_fused(
        &self,
        function: *mut c_void,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<()> {
        let launch: Symbol<
            unsafe extern "C" fn(
                *mut c_void,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                *mut c_void,
                *mut *mut c_void,
                *mut *mut c_void,
            ) -> i32,
        > = self.lib.get(b"hipModuleLaunchKernel")?;
        let sync: Symbol<unsafe extern "C" fn(u64) -> i32> = self.lib.get(b"hipCtxSynchronize")?;

        let r = unsafe {
            launch(
                function,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,                    // shared memory
                std::ptr::null_mut(), // default stream
                params.as_mut_ptr(),  // kernelParams
                std::ptr::null_mut(), // no extra
            )
        };
        if r != 0 {
            anyhow::bail!("hipModuleLaunchKernel failed with error {}", r);
        }
        let s = unsafe { sync(self.ctx()) };
        if s != 0 {
            anyhow::bail!(
                "hipCtxSynchronize after fused kernel failed with error {}",
                s
            );
        }
        Ok(())
    }

    // ---- device-side attempts (any error triggers the host fallback) ------

    unsafe fn try_rms_norm_f32_device(
        &self,
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()> {
        let fk = self
            .fused
            .as_ref()
            .and_then(|f| f.rms_norm.as_ref())
            .context("rms_norm HIP kernel not compiled/loaded")?;
        // Never trust the caller's len past the backing allocations.
        let len = len.min(input.len() / 4).min(output.len() / 4);
        if len == 0 {
            return Ok(());
        }
        let weight_elems = weight.len() / 4;
        let dim = if weight_elems == 0 {
            len
        } else {
            weight_elems.min(len)
        };
        if dim == 0 {
            return Ok(());
        }
        let rows = len / dim;
        if rows == 0 {
            return Ok(());
        }

        let in_ptr = input.as_ptr() as u64;
        let weight_ptr = weight.as_ptr() as u64;
        let out_ptr = output.as_ptr() as u64;
        let n = dim as u32;
        let weight_len = weight_elems as u32;
        let rows_u = rows as u32;
        let total = len as u32;
        let mut params: [*mut c_void; 8] = [
            &in_ptr as *const u64 as *mut c_void,
            &weight_ptr as *const u64 as *mut c_void,
            &out_ptr as *const u64 as *mut c_void,
            &n as *const u32 as *mut c_void,
            &weight_len as *const u32 as *mut c_void,
            &rows_u as *const u32 as *mut c_void,
            &total as *const u32 as *mut c_void,
            &eps as *const f32 as *mut c_void,
        ];
        const BLOCK: u32 = 256;
        let grid = ((rows_u + BLOCK - 1) / BLOCK).max(1);
        unsafe { self.launch_fused(fk.function, (grid, 1, 1), (BLOCK, 1, 1), &mut params) }
    }

    unsafe fn try_rope_f32_device(
        &self,
        input: &DmaBuf,
        pos: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<()> {
        let fk = self
            .fused
            .as_ref()
            .and_then(|f| f.rope.as_ref())
            .context("rope HIP kernel not compiled/loaded")?;
        if head_dim == 0 {
            return Ok(());
        }
        let x_len = input.len() / 4;
        // x is [num_heads, head_dim]: rotate every head, not only head 0.
        let pairs = x_len / 2;
        if pairs == 0 {
            return Ok(());
        }
        let x_ptr = input.as_ptr() as u64;
        let hd = head_dim as u32;
        let p = pos as u32;
        let pairs_u = pairs as u32;
        let mut params: [*mut c_void; 5] = [
            &x_ptr as *const u64 as *mut c_void,
            &hd as *const u32 as *mut c_void,
            &p as *const u32 as *mut c_void,
            &pairs_u as *const u32 as *mut c_void,
            &theta as *const f32 as *mut c_void,
        ];
        const BLOCK: u32 = 256;
        let grid = ((pairs_u + BLOCK - 1) / BLOCK).max(1);
        unsafe { self.launch_fused(fk.function, (grid, 1, 1), (BLOCK, 1, 1), &mut params) }
    }

    unsafe fn try_silu_mul_f32_device(
        &self,
        gate: &DmaBuf,
        up: &DmaBuf,
        output: &DmaBuf,
        len: usize,
    ) -> Result<()> {
        let fk = self
            .fused
            .as_ref()
            .and_then(|f| f.silu_mul.as_ref())
            .context("silu_mul HIP kernel not compiled/loaded")?;
        if len == 0 {
            return Ok(());
        }
        let gate_ptr = gate.as_ptr() as u64;
        let up_ptr = up.as_ptr() as u64;
        let out_ptr = output.as_ptr() as u64;
        let n = len as u32;
        let mut params: [*mut c_void; 4] = [
            &gate_ptr as *const u64 as *mut c_void,
            &up_ptr as *const u64 as *mut c_void,
            &out_ptr as *const u64 as *mut c_void,
            &n as *const u32 as *mut c_void,
        ];
        const BLOCK: u32 = 256;
        let grid = ((n + BLOCK - 1) / BLOCK).max(1);
        unsafe { self.launch_fused(fk.function, (grid, 1, 1), (BLOCK, 1, 1), &mut params) }
    }

    // ---- host fallbacks (D2H -> CPU kernel -> H2D) -------------------------

    fn host_rms_norm(
        &self,
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()> {
        let nbytes = len.saturating_mul(4).min(input.len());
        let mut in_bytes = vec![0u8; nbytes];
        self.copy_d2h(input, &mut in_bytes)?;
        let mut w_bytes = vec![0u8; weight.len()];
        self.copy_d2h(weight, &mut w_bytes)?;
        let mut x = bytes_to_f32(&in_bytes);
        let w = bytes_to_f32(&w_bytes);
        let dim = if w.is_empty() {
            x.len()
        } else {
            w.len().min(x.len())
        };
        if dim > 0 {
            for row in 0..(x.len() / dim) {
                novium_virt_kernels::rmsnorm_inplace(&mut x[row * dim..(row + 1) * dim], &w, eps);
            }
        }
        self.copy_h2d(&f32_to_bytes(&x), output)
    }

    fn host_rope(&self, input: &DmaBuf, pos: usize, head_dim: usize, theta: f32) -> Result<()> {
        let mut bytes = vec![0u8; input.len()];
        self.copy_d2h(input, &mut bytes)?;
        let mut x = bytes_to_f32(&bytes);
        novium_virt_kernels::rope_inplace(&mut x, head_dim, pos, theta);
        self.copy_h2d(&f32_to_bytes(&x), input)
    }

    fn host_silu_mul(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()> {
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
        let a_f32: Vec<f32> = a_host
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let b_f32: Vec<f32> = b_host
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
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
            anyhow::ensure!(
                host.len() <= device.len(),
                "H2D copy exceeds shared buffer length"
            );
            self.synchronize()?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    host.as_ptr(),
                    device.as_ptr() as *mut u8,
                    host.len(),
                );
            }
            return Ok(());
        }
        let hip_memcpy_h2d: Symbol<unsafe extern "C" fn(u64, *const u8, usize, i32) -> i32> =
            unsafe { self.lib.get(b"hipMemcpyHtoD") }?;
        let result =
            unsafe { hip_memcpy_h2d(device.as_ptr() as u64, host.as_ptr(), host.len(), 0) };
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
            anyhow::ensure!(
                host.len() <= device.len(),
                "D2H copy exceeds shared buffer length"
            );
            self.synchronize()?;
            unsafe {
                std::ptr::copy_nonoverlapping(device.as_ptr(), host.as_mut_ptr(), host.len());
            }
            return Ok(());
        }
        let hip_memcpy_d2h: Symbol<unsafe extern "C" fn(*mut u8, u64, usize, i32) -> i32> =
            unsafe { self.lib.get(b"hipMemcpyDtoH") }?;
        let result =
            unsafe { hip_memcpy_d2h(host.as_mut_ptr(), device.as_ptr() as u64, host.len(), 0) };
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
        match unsafe { self.try_rms_norm_f32_device(input, weight, output, len, eps) } {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "ROCm rms_norm_f32 HIP kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_rms_norm(input, weight, output, len, eps)
            }
        }
    }

    fn rope_f32(&self, input: &DmaBuf, pos: usize, head_dim: usize, theta: f32) -> Result<()> {
        match unsafe { self.try_rope_f32_device(input, pos, head_dim, theta) } {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "ROCm rope_f32 HIP kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_rope(input, pos, head_dim, theta)
            }
        }
    }

    fn silu_mul_f32(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()> {
        match unsafe { self.try_silu_mul_f32_device(gate, up, output, len) } {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "ROCm silu_mul_f32 HIP kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_silu_mul(gate, up, output, len)
            }
        }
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

impl Drop for RocmBackend {
    fn drop(&mut self) {
        // Release the HIP modules that back the cached function handles. The
        // hiprtc programs are destroyed immediately after code generation and
        // the hiprtc library is dropped at the end of new(), so nothing else
        // needs cleanup here.
        let fused = match self.fused.take() {
            Some(f) => f,
            None => return,
        };
        let unload: Result<Symbol<unsafe extern "C" fn(*mut c_void) -> i32>, _> =
            unsafe { self.lib.get(b"hipModuleUnload") };
        let unload = match unload {
            Ok(u) => u,
            Err(_) => {
                tracing::warn!("hipModuleUnload unavailable; HIP modules not unloaded on drop");
                return;
            }
        };
        for kernel in [fused.rms_norm, fused.rope, fused.silu_mul]
            .into_iter()
            .flatten()
        {
            let _ = unsafe { unload(kernel.module) };
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic loading / runtime compilation helpers.
// ---------------------------------------------------------------------------

/// Try a series of candidate names so older and newer ROCm installs both work.
/// The canonical name is first so it matches `DmaBuf::drop`'s `hipFree` lookup.
fn load_hip_runtime() -> Result<Library> {
    let mut last: Option<anyhow::Error> = None;
    for name in hip_runtime_candidates() {
        match unsafe { Library::new(name) } {
            Ok(lib) => return Ok(lib),
            Err(e) => last = Some(anyhow::Error::new(e)),
        }
    }
    match last {
        Some(e) => Err(e),
        None => anyhow::bail!("no HIP runtime candidate names configured"),
    }
}

/// Load the HIP RTC library. On Windows the DLL is version-suffixed
/// (`hiprtc64_<ver>.dll`), so we try a few known names and also scan the
/// current directory and the executable's directory for a matching file.
fn load_hiprtc_library() -> Option<Library> {
    for name in hiprtc_candidates() {
        if let Ok(lib) = unsafe { Library::new(name.as_str()) } {
            return Some(lib);
        }
    }
    None
}

fn hip_runtime_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["amdhip64.dll", "hipamd64.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libamdhip64.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libamdhip64.so"]
    }
}

fn hiprtc_candidates() -> Vec<String> {
    #[cfg(not(target_os = "windows"))]
    {
        return vec![
            "libhiprtc.so".to_string(),
            "libhiprtc.so.6".to_string(),
            "libhiprtc.so.5".to_string(),
            "libhiprtc.so.4".to_string(),
        ];
    }
    #[cfg(target_os = "windows")]
    {
        let mut names: Vec<String> = vec![
            "hiprtc.dll".to_string(),
            "hiprtc64.dll".to_string(),
            "hiprtc64_601.dll".to_string(),
            "hiprtc64_60.dll".to_string(),
            "hiprtc64_600.dll".to_string(),
            "hiprtc64_55.dll".to_string(),
            "hiprtc64_50.dll".to_string(),
        ];
        // Discover version-suffixed DLLs next to the executable / in cwd.
        let mut dirs: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                dirs.push(parent.to_path_buf());
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            dirs.push(cwd);
        }
        for dir in dirs {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let file = entry.file_name();
                    let s = file.to_string_lossy();
                    if s.starts_with("hiprtc64_") && s.to_ascii_lowercase().ends_with(".dll") {
                        let full = entry.path().to_string_lossy().into_owned();
                        if !names.contains(&full) {
                            names.push(full);
                        }
                    }
                }
            }
        }
        names
    }
}

/// Retrieve the hiprtc compile log (best effort) for useful warnings.
unsafe fn program_log(api: &HiprtcApi, program: *mut c_void) -> String {
    let (get_size, get_log) = match (api.get_log_size, api.get_log) {
        (Some(a), Some(b)) => (a, b),
        _ => return String::new(),
    };
    let mut size: usize = 0;
    if get_size(program, &mut size) != 0 || size == 0 {
        return String::new();
    }
    let mut buf = vec![0u8; size];
    if get_log(program, buf.as_mut_ptr() as *mut c_char) != 0 {
        return String::new();
    }
    String::from_utf8_lossy(&buf).trim().to_string()
}

/// Compile one embedded source with hiprtc, load the resulting code object as
/// a HIP module and resolve `kernel_name` into a cached [`FusedKernel`]. On any
/// failure the hiprtc program is destroyed and a successfully created module is
/// unloaded, so nothing leaks.
unsafe fn compile_and_load(
    api: &HiprtcApi,
    module_api: &HipModuleApi,
    src: &str,
    kernel_name: &str,
) -> Result<FusedKernel> {
    let src_c = CString::new(src).context("HIP source contains a NUL byte")?;
    let name_c = CString::new(kernel_name)?;

    let mut program: *mut c_void = std::ptr::null_mut();
    let r = (api.create)(
        &mut program,
        src_c.as_ptr(),
        name_c.as_ptr(),
        0,
        std::ptr::null(),
        std::ptr::null(),
    );
    if r != 0 {
        anyhow::bail!(
            "hiprtcCreateProgram({}) failed with error {}",
            kernel_name,
            r
        );
    }

    let r = (api.compile)(program, 0, std::ptr::null());
    if r != 0 {
        let log = program_log(api, program);
        (api.destroy)(&mut program);
        anyhow::bail!(
            "hiprtcCompileProgram({}) failed with error {}: {}",
            kernel_name,
            r,
            log
        );
    }

    let mut code_size: usize = 0;
    let r = (api.get_code_size)(program, &mut code_size);
    if r != 0 || code_size == 0 {
        (api.destroy)(&mut program);
        anyhow::bail!(
            "hiprtcGetCodeSize({}) failed (error {}, size {})",
            kernel_name,
            r,
            code_size
        );
    }
    let mut code = vec![0u8; code_size];
    let r = (api.get_code)(program, code.as_mut_ptr() as *mut c_char);
    (api.destroy)(&mut program);
    if r != 0 {
        anyhow::bail!("hiprtcGetCode({}) failed with error {}", kernel_name, r);
    }

    let mut module: *mut c_void = std::ptr::null_mut();
    let r = (module_api.load_data)(&mut module, code.as_ptr() as *const c_void);
    if r != 0 {
        anyhow::bail!("hipModuleLoadData({}) failed with error {}", kernel_name, r);
    }
    let mut function: *mut c_void = std::ptr::null_mut();
    let r = (module_api.get_function)(&mut function, module, name_c.as_ptr());
    if r != 0 {
        (module_api.unload)(module);
        anyhow::bail!(
            "hipModuleGetFunction({}) failed with error {}",
            kernel_name,
            r
        );
    }
    Ok(FusedKernel { module, function })
}

/// Best-effort compilation of all three kernels. Returns `None` only when
/// hiprtc / module APIs are unavailable; otherwise each kernel is independently
/// optional (a failed one simply falls back on the host).
fn init_fused_kernels(hip_lib: &Library) -> Option<FusedKernels> {
    let rtc_lib = load_hiprtc_library()?;

    unsafe {
        macro_rules! sym {
            ($lib:expr, $name:expr) => {
                match $lib.get($name) {
                    Ok(s) => *s,
                    Err(_) => {
                        tracing::warn!(
                            symbol = std::str::from_utf8($name).unwrap_or("<binary>"),
                            "HIP RTC/module symbol unavailable; using host fallback for fused kernels"
                        );
                        return None;
                    }
                }
            };
        }

        let api = HiprtcApi {
            create: sym!(rtc_lib, b"hiprtcCreateProgram"),
            compile: sym!(rtc_lib, b"hiprtcCompileProgram"),
            get_code_size: sym!(rtc_lib, b"hiprtcGetCodeSize"),
            get_code: sym!(rtc_lib, b"hiprtcGetCode"),
            destroy: sym!(rtc_lib, b"hiprtcDestroyProgram"),
            get_log_size: rtc_lib.get(b"hiprtcGetProgramLogSize").ok().map(|s| *s),
            get_log: rtc_lib.get(b"hiprtcGetProgramLog").ok().map(|s| *s),
        };
        let module_api = HipModuleApi {
            load_data: sym!(hip_lib, b"hipModuleLoadData"),
            get_function: sym!(hip_lib, b"hipModuleGetFunction"),
            unload: sym!(hip_lib, b"hipModuleUnload"),
        };

        let mut fused = FusedKernels {
            rms_norm: None,
            rope: None,
            silu_mul: None,
        };
        for (src, name, slot) in [
            (HIP_RMS_NORM, "rms_norm_kernel", &mut fused.rms_norm),
            (HIP_ROPE, "rope_kernel", &mut fused.rope),
            (HIP_SILU_MUL, "silu_mul_kernel", &mut fused.silu_mul),
        ] {
            match compile_and_load(&api, &module_api, src, name) {
                Ok(k) => *slot = Some(k),
                Err(e) => tracing::warn!("{}: {}; using host fallback for this op", name, e),
            }
        }
        Some(fused)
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
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        "librocblas.so"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_source_rotates_every_head() {
        assert!(HIP_ROPE.contains("unsigned int freq_i = i % head_dim"));
    }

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

    // Compile-only / no-GPU checks: the embedded HIP source is non-empty and
    // declares the expected kernels, and the byte helpers round-trip exactly.
    // Fallback math is delegated to novium_virt_kernels, whose functions are
    // already tested, so host fallback matches CPU semantics by construction.
    #[test]
    fn test_embedded_hip_sources() {
        for (src, name) in [
            (HIP_RMS_NORM, "rms_norm_kernel"),
            (HIP_ROPE, "rope_kernel"),
            (HIP_SILU_MUL, "silu_mul_kernel"),
        ] {
            assert!(!src.is_empty(), "{} source must be non-empty", name);
            assert!(
                src.contains("extern \"C\" __global__ void"),
                "{} must be a HIP global kernel",
                name
            );
            assert!(src.contains(name), "{} source must define {}", name, name);
            assert!(
                src.contains("blockIdx.x") && src.contains("threadIdx.x"),
                "{} must use HIP thread indices",
                name
            );
        }
        assert!(HIP_RMS_NORM.contains("rsqrtf"));
        assert!(HIP_RMS_NORM.contains("weight"));
        assert!(
            HIP_ROPE.contains("powf") && HIP_ROPE.contains("cosf") && HIP_ROPE.contains("sinf")
        );
        assert!(HIP_SILU_MUL.contains("expf"));
    }

    #[test]
    fn test_host_fallback_helpers() {
        let vals = [1.0f32, -2.5, 3.25, f32::NAN];
        let bytes = f32_to_bytes(&vals);
        let back = bytes_to_f32(&bytes);
        assert_eq!(back.len(), vals.len());
        for (a, b) in vals.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Silu-mul host fallback produces the expected elementwise result.
        let gate = [0.0f32, 1.0, -1.0, 2.0];
        let up = [1.0f32, 2.0, 3.0, 4.0];
        let mut out = [0.0f32; 4];
        novium_virt_kernels::silu_mul_into(&mut out, &gate, &up);
        for i in 0..4 {
            let expected = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
            assert!(
                (out[i] - expected).abs() < 1e-6,
                "silu_mul mismatch at {}",
                i
            );
        }

        // RoPE host fallback leaves a single pair rotated as expected.
        let mut x = [1.0f32, 0.0];
        novium_virt_kernels::rope_inplace(&mut x, 2, 0, 1000.0);
        assert!((x[0] - 1.0).abs() < 1e-6 && x[1].abs() < 1e-6);
    }
}
