//! Intel oneAPI backend via dynamic loading.
//! Uses oneMKL for GEMM and Level Zero / oneAPI runtime for memory management.
//!
//! Device-native fused kernels (rms_norm / RoPE / SiLU-mul) are compiled at
//! runtime from the embedded OpenCL C sources below (`clCreateProgramWithSource`
//! + `clBuildProgram` + `clCreateKernel` + `clEnqueueNDRangeKernel`). No offline
//! compiler (`openclc`) is needed: the Intel OpenCL runtime compiles the sources
//! for the target CPU/GPU device. If any step is unavailable or fails (loader
//! missing, symbol missing, build error, launch/sync error) the op falls back
//! to the exact same host kernels used by `novium-virt-kernels`
//! (D2H -> CPU -> H2D) and logs a warning. These ops never silently succeed
//! without doing the computation.
//!
//! The shim (`nve_oneapi_*`) remains the owner of context creation, allocation,
//! copies and GEMM. When it exports its underlying OpenCL handles we reuse its
//! context/device/queue so kernels share the context that owns the DmaBuf
//! memory; otherwise we create a private OpenCL context from the first platform
//! and device. If the OpenCL loader is missing we keep the shim-only path.
//!
//! Shared-memory semantics: integrated Intel GPUs (Iris/UHD) have no private
//! VRAM. For devices whose name matches
//! [`crate::dispatch::is_integrated`], `alloc` prefers OpenCL-style shared
//! virtual memory exposed by the shim (`nve_oneapi_svm_alloc`, same ABI as
//! `nve_oneapi_alloc`) so the buffer is backed by system RAM and shared between
//! host and device. If the shim lacks the symbol or the allocation fails, it
//! falls back to the ordinary `nve_oneapi_alloc`. SVM copies still go through
//! the shim copy helpers (which handle SVM map/coherence), and SVM buffers are
//! freed by the corresponding shim free symbol in `DmaBuf::drop`.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{bail, Context, Result};
use libloading::{Library, Symbol};
use std::ffi::CString;
use std::os::raw::{c_char, c_void};
use std::ptr;
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Embedded OpenCL C sources (plain OpenCL C, no extensions / no offline build).
// Each uses one work-item per row / pair / element respectively and mirrors the
// semantics of novium_virt_kernels::{rmsnorm_inplace, rope_inplace,
// silu_mul_into} exactly.
// ---------------------------------------------------------------------------

/// One work-item per row. Reduces the row's sum of squares, then writes
/// `out[i] = in[i] * rsqrt(sum/n + eps) * weight[i]`. Trailing elements (when
/// `len` is not a multiple of the row width) are copied through by row 0.
const CL_SOURCE_RMS_NORM: &str = r#"
__kernel void rms_norm_f32(
    __global const float *input,
    __global const float *weight,
    __global float *output,
    const int n,
    const int weight_len,
    const int rows,
    const int total,
    const float eps)
{
    int row = (int)get_global_id(0);
    if (row >= rows) return;

    int base = row * n;
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = input[base + i];
        ss += v * v;
    }
    float inv = 1.0f / sqrt(ss / (float)n + eps);

    for (int i = 0; i < n; ++i) {
        float w = (i < weight_len) ? weight[i] : 1.0f;
        output[base + i] = input[base + i] * inv * w;
    }

    if (row == 0) {
        for (int idx = rows * n; idx < total; ++idx) {
            output[idx] = input[idx];
        }
    }
}
"#;

/// One work-item per (token, pair): rotate adjacent pairs (i, i+1) by
/// `angle = pos * pow(theta, -i/head_dim)`, matching `rope_inplace`.
const CL_SOURCE_ROPE: &str = r#"
__kernel void rope_f32(
    __global float *x,
    const int head_dim,
    const int pos,
    const int pairs,
    const float theta)
{
    int pair = (int)get_global_id(0);
    if (pair >= pairs) return;

    int i = pair * 2;
    int freq_i = i % head_dim;
    float angle = (float)pos * pow(theta, -(float)freq_i / (float)head_dim);
    float c = cos(angle);
    float s = sin(angle);
    float x0 = x[i];
    float x1 = x[i + 1];
    x[i]     = x0 * c - x1 * s;
    x[i + 1] = x0 * s + x1 * c;
}
"#;

/// One work-item per element: `out[i] = silu(gate[i]) * up[i]` where
/// `silu(z) = z / (1 + exp(-z))`, matching `silu_mul_into`.
const CL_SOURCE_SILU_MUL: &str = r#"
__kernel void silu_mul_f32(
    __global const float *gate,
    __global const float *up,
    __global float *output,
    const int len)
{
    int i = (int)get_global_id(0);
    if (i >= len) return;

    float g = gate[i];
    float u = up[i];
    output[i] = (g / (1.0f + exp(-g))) * u;
}
"#;

// ---------------------------------------------------------------------------
// Minimal OpenCL C ABI (raw fn pointers obtained from the loader at runtime).
// ---------------------------------------------------------------------------

type ClInt = i32;
type ClUint = u32;
type ClBitfield = u64;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClCommandQueue = *mut c_void;
type ClEvent = *mut c_void;
type ClContextProperties = isize; // intptr_t

const CL_DEVICE_TYPE_ALL: ClBitfield = 0xFFFF_FFFF;
const CL_PROGRAM_BUILD_LOG: ClUint = 0x2202;

type FnGetPlatformIds = unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
type FnGetDeviceIds =
    unsafe extern "C" fn(ClPlatformId, ClBitfield, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt;
// The notify callbacks are always passed as NULL; a void pointer keeps the
// declaration simple and is ABI-compatible for that use.
type FnCreateContext = unsafe extern "C" fn(
    *const ClContextProperties,
    ClUint,
    *const ClDeviceId,
    *const c_void,
    *mut c_void,
    *mut ClInt,
) -> ClContext;
type FnCreateProgramWithSource = unsafe extern "C" fn(
    ClContext,
    ClUint,
    *const *const c_char,
    *const usize,
    *mut ClInt,
) -> ClProgram;
type FnBuildProgram = unsafe extern "C" fn(
    ClProgram,
    ClUint,
    *const ClDeviceId,
    *const c_char,
    *const c_void,
    *mut c_void,
) -> ClInt;
type FnCreateCommandQueue =
    unsafe extern "C" fn(ClContext, ClDeviceId, ClBitfield, *mut ClInt) -> ClCommandQueue;
type FnCreateKernel = unsafe extern "C" fn(ClProgram, *const c_char, *mut ClInt) -> ClKernel;
type FnSetKernelArg = unsafe extern "C" fn(ClKernel, ClUint, usize, *const c_void) -> ClInt;
type FnEnqueueNdrangeKernel = unsafe extern "C" fn(
    ClCommandQueue,
    ClKernel,
    ClUint,
    *const usize,
    *const usize,
    *const usize,
    ClUint,
    *const ClEvent,
    *mut ClEvent,
) -> ClInt;
type FnFinish = unsafe extern "C" fn(ClCommandQueue) -> ClInt;
type FnGetProgramBuildInfo =
    unsafe extern "C" fn(ClProgram, ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
type FnReleaseProgram = unsafe extern "C" fn(ClProgram) -> ClInt;
type FnReleaseKernel = unsafe extern "C" fn(ClKernel) -> ClInt;
type FnReleaseCommandQueue = unsafe extern "C" fn(ClCommandQueue) -> ClInt;
type FnReleaseContext = unsafe extern "C" fn(ClContext) -> ClInt;

/// Owns the OpenCL loader, the resolved entry points and the compiled fused
/// kernels. All handles are only touched while the `OneApiBackend` mutex is
/// held, so the object is safe to share across threads.
struct OpenCl {
    _lib: Library,

    // Only the entry points needed after construction are retained; the
    // platform/device/context/program creation functions are used locally in
    // `load` and are not stored.
    set_kernel_arg: FnSetKernelArg,
    enqueue_ndrange_kernel: FnEnqueueNdrangeKernel,
    finish: FnFinish,
    get_program_build_info: Option<FnGetProgramBuildInfo>,
    release_program: FnReleaseProgram,
    release_kernel: FnReleaseKernel,
    release_command_queue: FnReleaseCommandQueue,
    release_context: FnReleaseContext,

    context: ClContext,
    device: ClDeviceId,
    queue: ClCommandQueue,
    program: ClProgram,
    kernel_rms_norm: ClKernel,
    kernel_rope: ClKernel,
    kernel_silu_mul: ClKernel,
    /// A context/queue obtained from the shim is owned by the shim and must not
    /// be released here; only handles we created ourselves are released.
    owns_context: bool,
    owns_queue: bool,
}

unsafe impl Send for OpenCl {}
unsafe impl Sync for OpenCl {}

impl Drop for OpenCl {
    fn drop(&mut self) {
        unsafe {
            if !self.kernel_rms_norm.is_null() {
                (self.release_kernel)(self.kernel_rms_norm);
            }
            if !self.kernel_rope.is_null() {
                (self.release_kernel)(self.kernel_rope);
            }
            if !self.kernel_silu_mul.is_null() {
                (self.release_kernel)(self.kernel_silu_mul);
            }
            if !self.program.is_null() {
                (self.release_program)(self.program);
            }
            if self.owns_queue && !self.queue.is_null() {
                (self.release_command_queue)(self.queue);
            }
            if self.owns_context && !self.context.is_null() {
                (self.release_context)(self.context);
            }
        }
    }
}

impl OpenCl {
    /// Load the OpenCL loader, resolve the entry points we need and build the
    /// three embedded kernels. Returns an error (never panics) on any failure;
    /// the caller turns that into the shim-only path or a host fallback.
    fn load(shim_lib: &Library, shim_ctx: u64) -> Result<Self> {
        let lib = unsafe { Library::new(opencl_lib_name()) }
            .with_context(|| format!("OpenCL loader '{}' not found", opencl_lib_name()))?;

        macro_rules! load_sym {
            ($name:expr, $ty:ty) => {{
                let symbol: Symbol<$ty> = unsafe { lib.get($name) }.with_context(|| {
                    format!("OpenCL symbol {} not found", String::from_utf8_lossy($name))
                })?;
                *symbol
            }};
        }

        let get_platform_ids: FnGetPlatformIds = load_sym!(b"clGetPlatformIDs", FnGetPlatformIds);
        let get_device_ids: FnGetDeviceIds = load_sym!(b"clGetDeviceIDs", FnGetDeviceIds);
        let create_context: FnCreateContext = load_sym!(b"clCreateContext", FnCreateContext);
        let create_program_with_source: FnCreateProgramWithSource =
            load_sym!(b"clCreateProgramWithSource", FnCreateProgramWithSource);
        let build_program: FnBuildProgram = load_sym!(b"clBuildProgram", FnBuildProgram);
        let create_command_queue: FnCreateCommandQueue =
            load_sym!(b"clCreateCommandQueue", FnCreateCommandQueue);
        let create_kernel: FnCreateKernel = load_sym!(b"clCreateKernel", FnCreateKernel);
        let set_kernel_arg: FnSetKernelArg = load_sym!(b"clSetKernelArg", FnSetKernelArg);
        let enqueue_ndrange_kernel: FnEnqueueNdrangeKernel =
            load_sym!(b"clEnqueueNDRangeKernel", FnEnqueueNdrangeKernel);
        let finish: FnFinish = load_sym!(b"clFinish", FnFinish);
        let get_program_build_info: Option<FnGetProgramBuildInfo> =
            unsafe { lib.get(b"clGetProgramBuildInfo") }
                .ok()
                .map(|s| *s);
        let release_program: FnReleaseProgram = load_sym!(b"clReleaseProgram", FnReleaseProgram);
        let release_kernel: FnReleaseKernel = load_sym!(b"clReleaseKernel", FnReleaseKernel);
        let release_command_queue: FnReleaseCommandQueue =
            load_sym!(b"clReleaseCommandQueue", FnReleaseCommandQueue);
        let release_context: FnReleaseContext = load_sym!(b"clReleaseContext", FnReleaseContext);

        // Prefer the context/device/queue owned by the shim so the kernels run
        // in the same context that allocated the DmaBuf memory. The exact
        // export names are shim-specific; both common signatures (with and
        // without the shim context argument) are tried. Any handle we cannot
        // obtain is created ourselves below.
        let shim_context = unsafe {
            shim_handle(
                shim_lib,
                &[
                    b"nve_oneapi_cl_context",
                    b"nve_oneapi_get_cl_context",
                    b"nve_oneapi_cl_ctx",
                ],
                shim_ctx,
            )
        };
        let shim_device = unsafe {
            shim_handle(
                shim_lib,
                &[b"nve_oneapi_cl_device", b"nve_oneapi_get_cl_device"],
                shim_ctx,
            )
        };
        let shim_queue = unsafe {
            shim_handle(
                shim_lib,
                &[
                    b"nve_oneapi_cl_queue",
                    b"nve_oneapi_get_cl_command_queue",
                    b"nve_oneapi_cl_cmd_queue",
                ],
                shim_ctx,
            )
        };

        let mut owns_context = false;
        let (context, device) = match (shim_context, shim_device) {
            (Some(c), Some(d)) => (c as ClContext, d as ClDeviceId),
            _ => {
                let mut platform: ClPlatformId = ptr::null_mut();
                let mut n_platforms: ClUint = 0;
                cl_check(
                    unsafe { get_platform_ids(0, ptr::null_mut(), &mut n_platforms) },
                    "clGetPlatformIDs(count)",
                )?;
                anyhow::ensure!(n_platforms > 0, "no OpenCL platforms available");
                cl_check(
                    unsafe { get_platform_ids(n_platforms, &mut platform, ptr::null_mut()) },
                    "clGetPlatformIDs(list)",
                )?;
                anyhow::ensure!(
                    !platform.is_null(),
                    "clGetPlatformIDs returned a null platform"
                );

                let mut dev: ClDeviceId = ptr::null_mut();
                let mut n_devices: ClUint = 0;
                cl_check(
                    unsafe {
                        get_device_ids(
                            platform,
                            CL_DEVICE_TYPE_ALL,
                            0,
                            ptr::null_mut(),
                            &mut n_devices,
                        )
                    },
                    "clGetDeviceIDs(count)",
                )?;
                anyhow::ensure!(n_devices > 0, "no OpenCL devices available");
                cl_check(
                    unsafe {
                        get_device_ids(
                            platform,
                            CL_DEVICE_TYPE_ALL,
                            n_devices,
                            &mut dev,
                            ptr::null_mut(),
                        )
                    },
                    "clGetDeviceIDs(list)",
                )?;
                anyhow::ensure!(!dev.is_null(), "clGetDeviceIDs returned a null device");

                let mut err = 0;
                let ctx = unsafe {
                    create_context(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err)
                };
                anyhow::ensure!(
                    err == 0 && !ctx.is_null(),
                    "clCreateContext failed with error {}",
                    err
                );
                owns_context = true;
                (ctx, dev)
            }
        };

        let mut owns_queue = false;
        let queue = match shim_queue {
            Some(q) => q as ClCommandQueue,
            None => {
                let mut err = 0;
                let q = unsafe { create_command_queue(context, device, 0, &mut err) };
                anyhow::ensure!(
                    err == 0 && !q.is_null(),
                    "clCreateCommandQueue failed with error {}",
                    err
                );
                owns_queue = true;
                q
            }
        };

        // Constructing the owner now lets `Drop` clean up every handle created
        // so far if any of the remaining build steps fails.
        let mut state = Self {
            _lib: lib,
            set_kernel_arg,
            enqueue_ndrange_kernel,
            finish,
            get_program_build_info,
            release_program,
            release_kernel,
            release_command_queue,
            release_context,
            context,
            device,
            queue,
            program: ptr::null_mut(),
            kernel_rms_norm: ptr::null_mut(),
            kernel_rope: ptr::null_mut(),
            kernel_silu_mul: ptr::null_mut(),
            owns_context,
            owns_queue,
        };

        // One program, three sources; clCreateProgramWithSource concatenates
        // them in order. Passing explicit lengths keeps the sources NUL-free.
        let sources: [*const c_char; 3] = [
            CL_SOURCE_RMS_NORM.as_ptr() as *const c_char,
            CL_SOURCE_ROPE.as_ptr() as *const c_char,
            CL_SOURCE_SILU_MUL.as_ptr() as *const c_char,
        ];
        let lengths: [usize; 3] = [
            CL_SOURCE_RMS_NORM.len(),
            CL_SOURCE_ROPE.len(),
            CL_SOURCE_SILU_MUL.len(),
        ];
        let mut err = 0;
        state.program = unsafe {
            create_program_with_source(
                state.context,
                3,
                sources.as_ptr(),
                lengths.as_ptr(),
                &mut err,
            )
        };
        anyhow::ensure!(
            err == 0 && !state.program.is_null(),
            "clCreateProgramWithSource failed with error {}",
            err
        );

        let build_err = unsafe {
            build_program(
                state.program,
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if build_err != 0 {
            let log = state.build_log();
            bail!("clBuildProgram failed with error {}: {}", build_err, log);
        }

        state.kernel_rms_norm =
            unsafe { create_cl_kernel(create_kernel, state.program, "rms_norm_f32") }?;
        state.kernel_rope = unsafe { create_cl_kernel(create_kernel, state.program, "rope_f32") }?;
        state.kernel_silu_mul =
            unsafe { create_cl_kernel(create_kernel, state.program, "silu_mul_f32") }?;

        Ok(state)
    }

    fn build_log(&self) -> String {
        let Some(get_info) = self.get_program_build_info else {
            return String::new();
        };
        unsafe {
            let mut size = 0usize;
            if get_info(
                self.program,
                self.device,
                CL_PROGRAM_BUILD_LOG,
                0,
                ptr::null_mut(),
                &mut size,
            ) != 0
                || size == 0
            {
                return String::new();
            }
            let mut buf = vec![0u8; size];
            let mut written = 0usize;
            if get_info(
                self.program,
                self.device,
                CL_PROGRAM_BUILD_LOG,
                size,
                buf.as_mut_ptr() as *mut c_void,
                &mut written,
            ) != 0
            {
                return String::new();
            }
            String::from_utf8_lossy(&buf[..written.min(size)]).into_owned()
        }
    }

    unsafe fn set_ptr_arg(
        &self,
        kernel: ClKernel,
        index: ClUint,
        ptr_value: *const u8,
    ) -> Result<()> {
        let value = ptr_value as u64;
        cl_check(
            (self.set_kernel_arg)(
                kernel,
                index,
                std::mem::size_of::<u64>(),
                &value as *const u64 as *const c_void,
            ),
            "clSetKernelArg(pointer)",
        )
    }

    unsafe fn set_i32_arg(&self, kernel: ClKernel, index: ClUint, value: i32) -> Result<()> {
        cl_check(
            (self.set_kernel_arg)(
                kernel,
                index,
                std::mem::size_of::<i32>(),
                &value as *const i32 as *const c_void,
            ),
            "clSetKernelArg(i32)",
        )
    }

    unsafe fn set_f32_arg(&self, kernel: ClKernel, index: ClUint, value: f32) -> Result<()> {
        cl_check(
            (self.set_kernel_arg)(
                kernel,
                index,
                std::mem::size_of::<f32>(),
                &value as *const f32 as *const c_void,
            ),
            "clSetKernelArg(f32)",
        )
    }

    /// Enqueue a 1-D kernel with one work-item per `global` and wait for it to
    /// finish, so callers observe the results (and errors) synchronously.
    unsafe fn enqueue(&self, kernel: ClKernel, global: usize) -> Result<()> {
        if global == 0 {
            return Ok(());
        }
        let global_work_size = [global, 1usize, 1usize];
        cl_check(
            (self.enqueue_ndrange_kernel)(
                self.queue,
                kernel,
                1,
                ptr::null(),
                global_work_size.as_ptr(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null_mut(),
            ),
            "clEnqueueNDRangeKernel",
        )?;
        cl_check((self.finish)(self.queue), "clFinish")
    }
}

fn cl_check(err: ClInt, op: &str) -> Result<()> {
    anyhow::ensure!(err == 0, "{} failed with OpenCL error {}", op, err);
    Ok(())
}

unsafe fn create_cl_kernel(
    create_kernel: FnCreateKernel,
    program: ClProgram,
    name: &str,
) -> Result<ClKernel> {
    let name_c = CString::new(name).context("kernel name contains a NUL byte")?;
    let mut err = 0;
    let kernel = create_kernel(program, name_c.as_ptr(), &mut err);
    anyhow::ensure!(
        err == 0 && !kernel.is_null(),
        "clCreateKernel({}) failed with error {}",
        name,
        err
    );
    Ok(kernel)
}

/// Best-effort lookup of an OpenCL handle exported by the shim. Tries both the
/// `fn(shim_ctx) -> handle` and `fn() -> handle` ABIs; a zero handle is treated
/// as "not available". Unknown symbols are simply skipped.
unsafe fn shim_handle(lib: &Library, names: &[&[u8]], shim_ctx: u64) -> Option<u64> {
    for name in names {
        if let Ok(f) = lib.get::<unsafe extern "C" fn(u64) -> u64>(name) {
            let handle = f(shim_ctx);
            if handle != 0 {
                return Some(handle);
            }
        }
        if let Ok(f) = lib.get::<unsafe extern "C" fn() -> u64>(name) {
            let handle = f();
            if handle != 0 {
                return Some(handle);
            }
        }
    }
    None
}

pub struct OneApiBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
    /// Optional runtime-compiled OpenCL kernels. `None` means the shim-only
    /// path (host fallbacks for the fused ops).
    opencl: Mutex<Option<OpenCl>>,
}

unsafe impl Send for OneApiBackend {}
unsafe impl Sync for OneApiBackend {}

impl OneApiBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        let lib = unsafe { Library::new(oneapi_lib_name()) }.context("oneAPI library not found")?;

        let ctx_create: Symbol<unsafe extern "C" fn(*mut u64, i32) -> i32> =
            unsafe { lib.get(b"nve_oneapi_ctx_create") }?;
        let mut ctx = 0u64;
        let result = unsafe { ctx_create(&mut ctx, device_id) };
        if result != 0 {
            anyhow::bail!("oneAPI context creation failed with error {}", result);
        }

        let ctx_name: Symbol<unsafe extern "C" fn(u64, *mut i8, i32) -> i32> =
            unsafe { lib.get(b"nve_oneapi_device_name") }?;
        let mut name_buf = vec![0i8; 256];
        let result = unsafe { ctx_name(ctx, name_buf.as_mut_ptr(), 256) };
        if result != 0 {
            anyhow::bail!("oneAPI device name query failed with error {}", result);
        }
        let device_name = unsafe {
            std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        // Try to bring up device-native OpenCL kernels. Failure is not fatal:
        // the fused ops then transparently use their host fallbacks.
        let opencl = match OpenCl::load(&lib, ctx) {
            Ok(cl) => {
                tracing::info!(
                    device = device_id,
                    "oneAPI OpenCL fused kernels compiled successfully"
                );
                Some(cl)
            }
            Err(e) => {
                tracing::warn!(
                    device = device_id,
                    error = %e,
                    "oneAPI OpenCL kernels unavailable; using host fallbacks for fused ops"
                );
                None
            }
        };

        tracing::info!(device = device_id, name = %device_name, "oneAPI backend initialized");
        Ok(Self {
            lib,
            ctx: Mutex::new(ctx),
            device_id,
            device_name,
            opencl: Mutex::new(opencl),
        })
    }

    fn ctx(&self) -> u64 {
        *self.ctx.lock().unwrap()
    }

    // ---- device-side attempts (any error triggers the host fallback) ------

    fn try_rms_norm_f32_device(
        &self,
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()> {
        let guard = self.opencl.lock().unwrap();
        let cl = guard.as_ref().context("OpenCL runtime unavailable")?;

        // Clamp to the actual allocation sizes so the kernel never reads or
        // writes past the buffers (the host fallback applies the same caps).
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

        // With no weights the kernel still receives a pointer argument, but
        // weight_len == 0 means it is never dereferenced; pass `input` so we
        // never hand clSetKernelArg a null buffer pointer.
        let weight_ptr = if weight_elems == 0 {
            input.as_ptr()
        } else {
            weight.as_ptr()
        };

        let kernel = cl.kernel_rms_norm;
        unsafe {
            cl.set_ptr_arg(kernel, 0, input.as_ptr())?;
            cl.set_ptr_arg(kernel, 1, weight_ptr)?;
            cl.set_ptr_arg(kernel, 2, output.as_ptr())?;
            cl.set_i32_arg(kernel, 3, dim as i32)?;
            cl.set_i32_arg(kernel, 4, weight_elems as i32)?;
            cl.set_i32_arg(kernel, 5, rows as i32)?;
            cl.set_i32_arg(kernel, 6, len as i32)?;
            cl.set_f32_arg(kernel, 7, eps)?;
            cl.enqueue(kernel, rows)?;
        }
        Ok(())
    }

    fn try_rope_f32_device(
        &self,
        input: &DmaBuf,
        pos: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<()> {
        let guard = self.opencl.lock().unwrap();
        let cl = guard.as_ref().context("OpenCL runtime unavailable")?;

        if head_dim == 0 || input.is_empty() {
            return Ok(());
        }
        let x_len = input.len() / 4;
        // x is [num_heads, head_dim]: rotate every head, not only head 0.
        let pairs = x_len / 2;
        if pairs == 0 {
            return Ok(());
        }

        let kernel = cl.kernel_rope;
        unsafe {
            cl.set_ptr_arg(kernel, 0, input.as_ptr())?;
            cl.set_i32_arg(kernel, 1, head_dim as i32)?;
            cl.set_i32_arg(kernel, 2, pos as i32)?;
            cl.set_i32_arg(kernel, 3, pairs as i32)?;
            cl.set_f32_arg(kernel, 4, theta)?;
            cl.enqueue(kernel, pairs)?;
        }
        Ok(())
    }

    fn try_silu_mul_f32_device(
        &self,
        gate: &DmaBuf,
        up: &DmaBuf,
        output: &DmaBuf,
        len: usize,
    ) -> Result<()> {
        let guard = self.opencl.lock().unwrap();
        let cl = guard.as_ref().context("OpenCL runtime unavailable")?;

        let n = len
            .min(gate.len() / 4)
            .min(up.len() / 4)
            .min(output.len() / 4);
        if n == 0 {
            return Ok(());
        }

        let kernel = cl.kernel_silu_mul;
        unsafe {
            cl.set_ptr_arg(kernel, 0, gate.as_ptr())?;
            cl.set_ptr_arg(kernel, 1, up.as_ptr())?;
            cl.set_ptr_arg(kernel, 2, output.as_ptr())?;
            cl.set_i32_arg(kernel, 3, n as i32)?;
            cl.enqueue(kernel, n)?;
        }
        Ok(())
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
        rms_norm_host_compute(&mut x, &w, eps);
        self.copy_h2d(&f32_to_bytes(&x), output)
    }

    fn host_rope(&self, input: &DmaBuf, pos: usize, head_dim: usize, theta: f32) -> Result<()> {
        let mut bytes = vec![0u8; input.len()];
        self.copy_d2h(input, &mut bytes)?;
        let mut x = bytes_to_f32(&bytes);
        rope_host_compute(&mut x, head_dim, pos, theta);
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
        silu_mul_host_compute(&mut out, &g[..n], &u[..n]);
        self.copy_h2d(&f32_to_bytes(&out), output)
    }
}

impl ComputeBackend for OneApiBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::OneApi
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
        let mut ptr = 0u64;

        // Integrated GPUs have no dedicated VRAM. Prefer OpenCL-style shared
        // virtual memory through the shim when it is available; allocation
        // failures (or a shim that does not export the symbol) fall back to the
        // ordinary allocation below.
        if crate::dispatch::is_integrated(&self.device_name) {
            let svm_symbols: [&[u8]; 2] = [b"nve_oneapi_svm_alloc", b"nve_oneapi_alloc_svm"];
            for symbol in svm_symbols {
                let svm_alloc: Result<
                    Symbol<unsafe extern "C" fn(u64, usize, *mut u64) -> i32>,
                    _,
                > = unsafe { self.lib.get(symbol) };
                if let Ok(svm_alloc) = svm_alloc {
                    let result = unsafe { svm_alloc(self.ctx(), bytes, &mut ptr) };
                    if result == 0 {
                        tracing::debug!(
                            device = %self.device_name,
                            "using oneAPI shared virtual memory for integrated device"
                        );
                        return Ok(DmaBuf::oneapi_shared(
                            ptr as *mut u8,
                            bytes,
                            self.device_id,
                            self.ctx(),
                        ));
                    }
                    tracing::warn!(
                        device = %self.device_name,
                        error = result,
                        "oneAPI SVM allocation failed; falling back to nve_oneapi_alloc"
                    );
                    ptr = 0;
                }
            }
        }

        let alloc_fn: Symbol<unsafe extern "C" fn(u64, usize, *mut u64) -> i32> =
            unsafe { self.lib.get(b"nve_oneapi_alloc") }?;
        let result = unsafe { alloc_fn(self.ctx(), bytes, &mut ptr) };
        if result != 0 {
            anyhow::bail!("oneAPI alloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(host.len() <= device.len(), "H2D copy exceeds buffer length");
        // SVM may be coarse-grained, so keep using the shim copy helper (it
        // performs any map/coherence work). Prefer an SVM-specific symbol when
        // one is exported; a shared pointer must not be treated as a plain
        // host memcpy unless the shim says it is fine-grained.
        let copy_symbol: &[u8] = if device.is_shared() {
            b"nve_oneapi_svm_copy_h2d"
        } else {
            b"nve_oneapi_copy_h2d"
        };
        let copy_fn: Symbol<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32> = match unsafe {
            self.lib
                .get::<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32>(copy_symbol)
        } {
            Ok(f) => f,
            Err(_) if device.is_shared() => unsafe {
                self.lib
                    .get::<unsafe extern "C" fn(u64, u64, *const u8, usize) -> i32>(
                        b"nve_oneapi_copy_h2d",
                    )
            }?,
            Err(e) => return Err(e.into()),
        };
        let result = unsafe {
            copy_fn(
                self.ctx(),
                device.as_ptr() as u64,
                host.as_ptr(),
                host.len(),
            )
        };
        if result != 0 {
            anyhow::bail!("oneAPI copy H2D failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(host.len() <= device.len(), "D2H copy exceeds buffer length");
        // See copy_h2d: SVM copies stay with the shim so coarse-grained
        // mappings remain correct; the copy itself is never skipped.
        let copy_symbol: &[u8] = if device.is_shared() {
            b"nve_oneapi_svm_copy_d2h"
        } else {
            b"nve_oneapi_copy_d2h"
        };
        let copy_fn: Symbol<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32> = match unsafe {
            self.lib
                .get::<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32>(copy_symbol)
        } {
            Ok(f) => f,
            Err(_) if device.is_shared() => unsafe {
                self.lib
                    .get::<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32>(
                        b"nve_oneapi_copy_d2h",
                    )
            }?,
            Err(e) => return Err(e.into()),
        };
        let result = unsafe {
            copy_fn(
                self.ctx(),
                host.as_mut_ptr(),
                device.as_ptr() as u64,
                host.len(),
            )
        };
        if result != 0 {
            anyhow::bail!("oneAPI copy D2H failed with error {}", result);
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
        let gemm_fn: Symbol<unsafe extern "C" fn(u64, i32, i32, i32, u64, u64, u64) -> i32> =
            unsafe { self.lib.get(b"nve_oneapi_gemm_f32") }?;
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
            anyhow::bail!("oneAPI GEMM failed with error {}", result);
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
        match self.try_rms_norm_f32_device(input, weight, output, len, eps) {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "oneAPI rms_norm_f32 OpenCL kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_rms_norm(input, weight, output, len, eps)
            }
        }
    }

    fn rope_f32(&self, input: &DmaBuf, pos: usize, head_dim: usize, theta: f32) -> Result<()> {
        match self.try_rope_f32_device(input, pos, head_dim, theta) {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "oneAPI rope_f32 OpenCL kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_rope(input, pos, head_dim, theta)
            }
        }
    }

    fn silu_mul_f32(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()> {
        match self.try_silu_mul_f32_device(gate, up, output, len) {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "oneAPI silu_mul_f32 OpenCL kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_silu_mul(gate, up, output, len)
            }
        }
    }

    fn synchronize(&self) -> Result<()> {
        let sync_fn: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"nve_oneapi_synchronize") }?;
        let result = unsafe { sync_fn(self.ctx()) };
        if result != 0 {
            anyhow::bail!("oneAPI synchronize failed with error {}", result);
        }
        Ok(())
    }
}

// ---- pure host-compute helpers (no GPU required, directly testable) --------

fn rms_norm_host_compute(x: &mut [f32], w: &[f32], eps: f32) {
    let dim = if w.is_empty() {
        x.len()
    } else {
        w.len().min(x.len())
    };
    if dim == 0 {
        return;
    }
    for row in 0..(x.len() / dim) {
        novium_virt_kernels::rmsnorm_inplace(&mut x[row * dim..(row + 1) * dim], w, eps);
    }
}

fn rope_host_compute(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    novium_virt_kernels::rope_inplace(x, head_dim, pos, theta);
}

fn silu_mul_host_compute(out: &mut [f32], gate: &[f32], up: &[f32]) {
    novium_virt_kernels::silu_mul_into(out, gate, up);
}

// ---- little-endian f32 <-> byte helpers shared by the host fallbacks ------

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

fn oneapi_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "novium_oneapi.dll"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "libnovium_oneapi.so"
    }
}

fn opencl_lib_name() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "OpenCL.dll"
    }
    #[cfg(target_os = "linux")]
    {
        "libOpenCL.so.1"
    }
    #[cfg(target_os = "macos")]
    {
        "libOpenCL.dylib"
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        "libOpenCL.so.1"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_source_rotates_every_head() {
        assert!(CL_SOURCE_ROPE.contains("int freq_i = i % head_dim"));
    }

    #[test]
    fn test_oneapi_backend_creation() {
        let backend = OneApiBackend::new(0);
        match backend {
            Ok(b) => {
                assert_eq!(b.backend_type(), BackendType::OneApi);
            }
            Err(e) => {
                println!("oneAPI not available in this environment: {}", e);
            }
        }
    }

    // No-GPU checks: the embedded sources are plain OpenCL C (no extensions),
    // declare the expected kernels and use one work-item per row/pair/element.
    #[test]
    fn test_embedded_opencl_sources() {
        let sources = [
            (CL_SOURCE_RMS_NORM, "rms_norm_f32", "sqrt"),
            (CL_SOURCE_ROPE, "rope_f32", "pow"),
            (CL_SOURCE_SILU_MUL, "silu_mul_f32", "exp"),
        ];
        for (src, name, op) in sources {
            assert!(src.contains("__kernel"), "missing __kernel in {}", name);
            assert!(src.contains(name), "missing kernel name {}", name);
            assert!(
                src.contains("get_global_id(0)"),
                "missing get_global_id in {}",
                name
            );
            assert!(src.contains(op), "missing {} builtin in {}", op, name);
            assert!(
                !src.contains("#pragma OPENCL EXTENSION"),
                "source {} uses an OpenCL extension",
                name
            );
        }
    }

    // No-GPU checks for the pure compute helpers used by the host fallback.
    #[test]
    fn test_host_fallback_compute_helpers() {
        // rms_norm: weight 1 => output RMS is 1.
        let mut x = [3.0f32, 4.0];
        rms_norm_host_compute(&mut x, &[1.0, 1.0], 0.0);
        let inv = 1.0f32 / (((3.0f32 * 3.0 + 4.0 * 4.0) / 2.0).sqrt());
        assert!((x[0] - 3.0 * inv).abs() < 1e-5);
        assert!((x[1] - 4.0 * inv).abs() < 1e-5);

        // rope: pos=1, theta=1 => angle=1 for the first pair.
        let mut v = [1.0f32, 0.0];
        rope_host_compute(&mut v, 2, 1, 1.0);
        assert!((v[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((v[1] - 1.0f32.sin()).abs() < 1e-5);

        // silu_mul: silu(0)=0, silu(1)=1/(1+exp(-1)).
        let mut out = [0.0f32; 2];
        silu_mul_host_compute(&mut out, &[0.0, 1.0], &[2.0, 3.0]);
        assert!(out[0].abs() < 1e-6);
        let expected = (1.0f32 / (1.0 + (-1.0f32).exp())) * 3.0;
        assert!((out[1] - expected).abs() < 1e-5);
    }

    #[test]
    fn test_byte_helpers_round_trip() {
        let vals = [1.0f32, -2.5, 3.25, f32::NAN];
        let bytes = f32_to_bytes(&vals);
        let back = bytes_to_f32(&bytes);
        assert_eq!(back.len(), vals.len());
        for (a, b) in vals.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
