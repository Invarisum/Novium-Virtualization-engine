//! Apple Metal backend via dynamic loading.
//!
//! `rms_norm_f32`, `rope_f32` and `silu_mul_f32` run as REAL device kernels via
//! runtime MSL compilation through the Objective-C runtime (no Xcode / Metal
//! SDK required at build time). At `new()` we dynamically load Metal.framework
//! and libobjc, compile the embedded MSL into an `MTLLibrary`, and build one
//! `MTLComputePipelineState` per kernel. All handles are raw pointers behind an
//! unsafe Send/Sync wrapper; every `new*` object is retained for the backend's
//! lifetime and released on `Drop`.
//!
//! If anything is unavailable (non-macOS, no Metal device, MSL compile error,
//! buffer wrap error, launch error) the fused ops fall back to the host kernels
//! from `novium-virt-kernels` (D2H -> CPU -> H2D) and log a warning. They never
//! silently succeed without doing the computation.
//!
//! Buffer management, GEMM and copies still go through the `libnovium_metal`
//! shim, exactly as before.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{bail, ensure, Context, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Embedded MSL (compiled by the Metal driver at runtime; no `metal` compiler
// needed). Every kernel uses a 1-D thread_per_threadgroup: one thread per row
// (rms_norm), per adjacent pair (rope) or per element (silu_mul). The math and
// the trailing/copy behaviour mirror the CPU kernels in novium-virt-kernels.
// ---------------------------------------------------------------------------

#[allow(dead_code)] // used by the macOS-only native path
const MSL_RMS_NORM: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void rms_norm_f32(
    device const float* in   [[buffer(0)]],
    device const float* w    [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    constant uint& wlen      [[buffer(4)]],
    constant uint& rows      [[buffer(5)]],
    constant uint& total     [[buffer(6)]],
    constant float& eps      [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) return;
    uint base = gid * n;
    float ss = 0.0f;
    for (uint i = 0; i < n; ++i) {
        float v = in[base + i];
        ss += v * v;
    }
    float inv = rsqrt(ss / float(n) + eps);
    for (uint i = 0; i < n; ++i) {
        float weight = (i < wlen) ? w[i] : 1.0f;
        out[base + i] = in[base + i] * inv * weight;
    }
    // Trailing elements (rows*n .. total) are copied through by thread 0.
    if (gid == 0u) {
        for (uint i = rows * n; i < total; ++i) out[i] = in[i];
    }
}
"#;

#[allow(dead_code)] // used by the macOS-only native path
const MSL_ROPE: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void rope_f32(
    device float* x         [[buffer(0)]],
    constant uint& head_dim [[buffer(1)]],
    constant uint& pos      [[buffer(2)]],
    constant uint& pairs    [[buffer(3)]],
    constant float& theta   [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pairs) return;
    uint i = gid * 2u;
    uint freq_i = i % head_dim;
    float freq = pow(theta, -float(freq_i) / float(head_dim));
    float angle = float(pos) * freq;
    float c = cos(angle);
    float s = sin(angle);
    float x0 = x[i];
    float x1 = x[i + 1u];
    x[i]     = x0 * c - x1 * s;
    x[i + 1u] = x0 * s + x1 * c;
}
"#;

#[allow(dead_code)] // used by the macOS-only native path
const MSL_SILU_MUL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant uint& len       [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= len) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}
"#;

/// C ABI `MTLSize` passed by value to `dispatchThreadgroups:threadsPerThreadgroup:`.
#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
struct MtlSize {
    width: usize,
    height: usize,
    depth: usize,
}

impl MtlSize {
    /// 1-D thread count/grid as required by these kernels.
    fn d1(n: usize) -> Self {
        Self {
            width: n,
            height: 1,
            depth: 1,
        }
    }
}

/// Call `objc_msgSend` with an explicitly cast ABI signature. `objc_msgSend`
/// is variadic in C, so Rust cannot call it directly; we transmute its raw
/// address to the exact non-variadic fn-pointer type for each selector.
macro_rules! objc_call {
    ($nm:expr, $sig:ty, $($args:expr),+ $(,)?) => {{
        let f: $sig = std::mem::transmute::<*mut c_void, $sig>(($nm).msg_send);
        f($($args),+)
    }};
}

#[allow(dead_code)]
unsafe fn register_sel(
    f: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    name: &str,
) -> Option<*mut c_void> {
    let c = CString::new(name).ok()?;
    let sel = f(c.as_ptr());
    if sel.is_null() {
        None
    } else {
        Some(sel)
    }
}

/// Raw Objective-C / Metal handles needed for native fused kernels.
///
/// All pointers are retained for the backend's lifetime and released in
/// `Drop`. Unsafe `Send`/`Sync` is sound: the handles are immutable after
/// construction, Metal APIs are thread-safe, and every dispatch is encoded
/// into its own command buffer.
#[allow(dead_code)]
struct NativeMetal {
    // Keep the loaded images alive for as long as the resolved pointers exist.
    _metal_lib: Library,
    _objc_lib: Library,

    msg_send: *mut c_void,
    sel_register_name: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    objc_get_class: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    objc_retain: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    objc_release: unsafe extern "C" fn(*mut c_void),

    device: *mut c_void,
    library: *mut c_void,
    pipe_rms: *mut c_void,
    pipe_rope: *mut c_void,
    pipe_silu: *mut c_void,

    nsstring_class: *mut c_void,

    sel_new_library: *mut c_void,
    sel_new_function: *mut c_void,
    sel_new_pipeline: *mut c_void,
    sel_new_queue: *mut c_void,
    sel_command_buffer: *mut c_void,
    sel_compute_encoder: *mut c_void,
    sel_set_pipeline: *mut c_void,
    sel_set_buffer: *mut c_void,
    sel_dispatch: *mut c_void,
    sel_end_encoding: *mut c_void,
    sel_commit: *mut c_void,
    sel_wait: *mut c_void,
    sel_string_utf8: *mut c_void,
    sel_new_buffer_no_copy: *mut c_void,
    sel_new_buffer_len: *mut c_void,
    sel_contents: *mut c_void,
    sel_localized_desc: *mut c_void,
    sel_utf8_string: *mut c_void,
}

unsafe impl Send for NativeMetal {}
unsafe impl Sync for NativeMetal {}

#[allow(dead_code)]
impl NativeMetal {
    #[cfg(target_os = "macos")]
    fn try_init() -> Option<Self> {
        let metal_lib = unsafe { Library::new("/System/Library/Frameworks/Metal.framework/Metal") }
            .map_err(|e| tracing::warn!("cannot load Metal.framework: {}", e))
            .ok()?;
        let objc_lib = unsafe { Library::new("/usr/lib/libobjc.A.dylib") }
            .map_err(|e| tracing::warn!("cannot load libobjc: {}", e))
            .ok()?;

        let create_device: unsafe extern "C" fn() -> *mut c_void =
            unsafe { *metal_lib.get(b"MTLCreateSystemDefaultDevice").ok()? };
        let sel_register: unsafe extern "C" fn(*const c_char) -> *mut c_void =
            unsafe { *objc_lib.get(b"sel_registerName").ok()? };
        let get_class: unsafe extern "C" fn(*const c_char) -> *mut c_void =
            unsafe { *objc_lib.get(b"objc_getClass").ok()? };
        let retain: unsafe extern "C" fn(*mut c_void) -> *mut c_void =
            unsafe { *objc_lib.get(b"objc_retain").ok()? };
        let release: unsafe extern "C" fn(*mut c_void) =
            unsafe { *objc_lib.get(b"objc_release").ok()? };
        let msg_send: *mut c_void = unsafe {
            let sym: Symbol<unsafe extern "C" fn()> = objc_lib.get(b"objc_msgSend").ok()?;
            *sym as *const () as *mut c_void
        };

        let s_new_library =
            unsafe { register_sel(sel_register, "newLibraryWithSource:options:error:")? };
        let s_new_function = unsafe { register_sel(sel_register, "newFunctionWithName:")? };
        let s_new_pipeline =
            unsafe { register_sel(sel_register, "newComputePipelineStateWithFunction:error:")? };
        let s_new_queue = unsafe { register_sel(sel_register, "newCommandQueue")? };
        let s_command_buffer = unsafe { register_sel(sel_register, "commandBuffer")? };
        // The real Metal selector is `computeCommandEncoder` (the task's
        // "computeEncoder" is shorthand for it).
        let s_compute_encoder = unsafe { register_sel(sel_register, "computeCommandEncoder")? };
        let s_set_pipeline = unsafe { register_sel(sel_register, "setPipelineState:")? };
        let s_set_buffer = unsafe { register_sel(sel_register, "setBuffer:offset:atIndex:")? };
        let s_dispatch =
            unsafe { register_sel(sel_register, "dispatchThreadgroups:threadsPerThreadgroup:")? };
        let s_end_encoding = unsafe { register_sel(sel_register, "endEncoding")? };
        let s_commit = unsafe { register_sel(sel_register, "commit")? };
        let s_wait = unsafe { register_sel(sel_register, "waitUntilCompleted")? };
        let s_string_utf8 = unsafe { register_sel(sel_register, "stringWithUTF8String:")? };
        let s_new_buffer_no_copy = unsafe {
            register_sel(
                sel_register,
                "newBufferWithBytesNoCopy:length:options:deallocator:",
            )?
        };
        let s_new_buffer_len =
            unsafe { register_sel(sel_register, "newBufferWithLength:options:")? };
        let s_contents = unsafe { register_sel(sel_register, "contents")? };
        let s_localized_desc = unsafe { register_sel(sel_register, "localizedDescription")? };
        let s_utf8_string = unsafe { register_sel(sel_register, "UTF8String")? };

        let ns_class_name = CString::new("NSString").ok()?;
        let nsstring_class = unsafe { get_class(ns_class_name.as_ptr()) };
        if nsstring_class.is_null() {
            return None;
        }

        // `MTLCreateSystemDefaultDevice` returns an autoreleased id; retain it.
        let device = unsafe { retain(create_device()) };
        if device.is_null() {
            tracing::warn!("MTLCreateSystemDefaultDevice returned nil");
            return None;
        }

        let mut nm = NativeMetal {
            _metal_lib: metal_lib,
            _objc_lib: objc_lib,
            msg_send,
            sel_register_name: sel_register,
            objc_get_class: get_class,
            objc_retain: retain,
            objc_release: release,
            device,
            library: std::ptr::null_mut(),
            pipe_rms: std::ptr::null_mut(),
            pipe_rope: std::ptr::null_mut(),
            pipe_silu: std::ptr::null_mut(),
            nsstring_class,
            sel_new_library: s_new_library,
            sel_new_function: s_new_function,
            sel_new_pipeline: s_new_pipeline,
            sel_new_queue: s_new_queue,
            sel_command_buffer: s_command_buffer,
            sel_compute_encoder: s_compute_encoder,
            sel_set_pipeline: s_set_pipeline,
            sel_set_buffer: s_set_buffer,
            sel_dispatch: s_dispatch,
            sel_end_encoding: s_end_encoding,
            sel_commit: s_commit,
            sel_wait: s_wait,
            sel_string_utf8: s_string_utf8,
            sel_new_buffer_no_copy: s_new_buffer_no_copy,
            sel_new_buffer_len: s_new_buffer_len,
            sel_contents: s_contents,
            sel_localized_desc: s_localized_desc,
            sel_utf8_string: s_utf8_string,
        };

        // Compile all three kernels into one MTLLibrary.
        let source = [MSL_RMS_NORM, MSL_ROPE, MSL_SILU_MUL].concat();
        match unsafe { nm.compile_library(&source) } {
            Some(lib) => nm.library = lib,
            None => {
                tracing::warn!("Metal MSL compilation failed; fused kernels use host fallback");
                return None;
            }
        }

        nm.pipe_rms = unsafe { nm.make_pipeline("rms_norm_f32") }?;
        nm.pipe_rope = unsafe { nm.make_pipeline("rope_f32") }?;
        nm.pipe_silu = unsafe { nm.make_pipeline("silu_mul_f32") }?;

        tracing::info!("Metal native fused kernels compiled (rms_norm/rope/silu_mul)");
        Some(nm)
    }

    #[cfg(not(target_os = "macos"))]
    fn try_init() -> Option<Self> {
        tracing::debug!("Metal native fused kernels require macOS; using host fallback");
        None
    }

    unsafe fn ns_string(&self, s: &str) -> Option<*mut c_void> {
        let c = CString::new(s).ok()?;
        let obj = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> *mut c_void,
            self.nsstring_class,
            self.sel_string_utf8,
            c.as_ptr()
        );
        if obj.is_null() {
            None
        } else {
            Some(obj)
        }
    }

    unsafe fn error_description(&self, err: *mut c_void) -> Option<String> {
        if err.is_null() {
            return None;
        }
        let desc = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
            err,
            self.sel_localized_desc
        );
        if desc.is_null() {
            return None;
        }
        let c = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char,
            desc,
            self.sel_utf8_string
        );
        if c.is_null() {
            None
        } else {
            Some(CStr::from_ptr(c).to_string_lossy().into_owned())
        }
    }

    unsafe fn compile_library(&self, source: &str) -> Option<*mut c_void> {
        let src = self.ns_string(source)?;
        let mut err: *mut c_void = std::ptr::null_mut();
        let lib = objc_call!(
            self,
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void,
            self.device,
            self.sel_new_library,
            src,
            std::ptr::null_mut(), // MTLCompileOptions* = nil
            &mut err as *mut *mut c_void,
        );
        if lib.is_null() {
            if let Some(msg) = self.error_description(err) {
                tracing::warn!("Metal MSL compile error: {}", msg);
            }
            return None;
        }
        Some(lib)
    }

    unsafe fn make_pipeline(&self, name: &str) -> Option<*mut c_void> {
        let name_ns = self.ns_string(name)?;
        let func = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void,
            self.library,
            self.sel_new_function,
            name_ns
        );
        if func.is_null() {
            return None;
        }
        let mut err: *mut c_void = std::ptr::null_mut();
        let pipe = objc_call!(
            self,
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> *mut c_void,
            self.device,
            self.sel_new_pipeline,
            func,
            &mut err as *mut *mut c_void,
        );
        if pipe.is_null() {
            if let Some(msg) = self.error_description(err) {
                tracing::warn!("Metal pipeline creation failed for {}: {}", name, msg);
            }
            return None;
        }
        Some(pipe)
    }

    /// Wrap a host/device-shared DmaBuf pointer without copying (Apple Silicon
    /// unified memory). A null deallocator means Metal does not own/free it;
    /// `DmaBuf::drop` remains responsible for the allocation.
    unsafe fn wrap_pointer(&self, ptr: *mut u8, bytes: usize) -> Option<*mut c_void> {
        if bytes == 0 || ptr.is_null() {
            return None;
        }
        let buf = objc_call!(
            self,
            unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
                *mut c_void,
            ) -> *mut c_void,
            self.device,
            self.sel_new_buffer_no_copy,
            ptr as *mut c_void,
            bytes,
            0usize,               // MTLStorageModeShared | MTLCPUCacheModeDefaultCache
            std::ptr::null_mut(), // no deallocator: DmaBuf owns the memory
        );
        if buf.is_null() {
            None
        } else {
            Some(buf)
        }
    }

    /// Metal-allocate a tiny shared buffer for a scalar uniform and fill it via
    /// `contents()`. Avoids the page-alignment requirement of no-copy buffers.
    unsafe fn uniform_bytes(&self, bytes: &[u8]) -> Option<*mut c_void> {
        let buf = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize) -> *mut c_void,
            self.device,
            self.sel_new_buffer_len,
            bytes.len().max(4),
            0usize, // shared storage
        );
        if buf.is_null() {
            return None;
        }
        let contents = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
            buf,
            self.sel_contents
        );
        if contents.is_null() {
            (self.objc_release)(buf);
            return None;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents as *mut u8, bytes.len());
        Some(buf)
    }

    unsafe fn release_buffers(&self, bufs: &[*mut c_void]) {
        for &b in bufs {
            if !b.is_null() {
                (self.objc_release)(b);
            }
        }
    }

    unsafe fn dispatch(
        &self,
        pipeline: *mut c_void,
        buffers: &[*mut c_void],
        threadgroups: MtlSize,
        threads: MtlSize,
    ) -> Result<()> {
        ensure!(!pipeline.is_null(), "compute pipeline is null");

        let queue = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
            self.device,
            self.sel_new_queue
        );
        ensure!(!queue.is_null(), "newCommandQueue returned nil");

        let cb = objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
            queue,
            self.sel_command_buffer
        );
        let enc = if cb.is_null() {
            std::ptr::null_mut()
        } else {
            objc_call!(
                self,
                unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
                cb,
                self.sel_compute_encoder
            )
        };
        if cb.is_null() || enc.is_null() {
            (self.objc_release)(queue);
            bail!("commandBuffer/computeCommandEncoder returned nil");
        }

        objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> (),
            enc,
            self.sel_set_pipeline,
            pipeline
        );
        for (i, &b) in buffers.iter().enumerate() {
            if !b.is_null() {
                objc_call!(
                    self,
                    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, usize, usize) -> (),
                    enc,
                    self.sel_set_buffer,
                    b,
                    0usize, // offset
                    i
                );
            }
        }
        objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void, MtlSize, MtlSize) -> (),
            enc,
            self.sel_dispatch,
            threadgroups,
            threads
        );
        objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> (),
            enc,
            self.sel_end_encoding
        );
        objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> (),
            cb,
            self.sel_commit
        );
        objc_call!(
            self,
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> (),
            cb,
            self.sel_wait
        );

        (self.objc_release)(queue);
        Ok(())
    }

    // ---- device-side attempts (any error triggers the host fallback) ------

    unsafe fn try_rms_norm_device(
        &self,
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()> {
        ensure!(!self.pipe_rms.is_null(), "rms_norm pipeline not compiled");
        let ibytes = len.saturating_mul(4).min(input.len());
        let total = ibytes / 4;
        let weight_elems = weight.len() / 4;
        let dim = if weight_elems == 0 {
            total
        } else {
            weight_elems.min(total)
        };
        if total == 0 || dim == 0 {
            return Ok(());
        }
        let rows = total / dim;
        if rows == 0 {
            return Ok(());
        }

        let mut bufs: Vec<*mut c_void> = Vec::with_capacity(8);
        bufs.push(
            self.wrap_pointer(input.as_ptr() as *mut u8, ibytes)
                .context("wrap rms_norm input")?,
        );
        bufs.push(if weight_elems > 0 {
            self.wrap_pointer(weight.as_ptr() as *mut u8, weight_elems * 4)
                .context("wrap rms_norm weight")?
        } else {
            std::ptr::null_mut()
        });
        bufs.push(
            self.wrap_pointer(output.as_ptr() as *mut u8, ibytes)
                .context("wrap rms_norm output")?,
        );
        bufs.push(
            self.uniform_bytes(&(dim as u32).to_le_bytes())
                .context("wrap n")?,
        );
        bufs.push(
            self.uniform_bytes(&(weight_elems as u32).to_le_bytes())
                .context("wrap wlen")?,
        );
        bufs.push(
            self.uniform_bytes(&(rows as u32).to_le_bytes())
                .context("wrap rows")?,
        );
        bufs.push(
            self.uniform_bytes(&(total as u32).to_le_bytes())
                .context("wrap total")?,
        );
        bufs.push(self.uniform_bytes(&eps.to_le_bytes()).context("wrap eps")?);

        const THREADS: usize = 128;
        let groups = (rows + THREADS - 1) / THREADS;
        let result = self.dispatch(
            self.pipe_rms,
            &bufs,
            MtlSize::d1(groups.max(1)),
            MtlSize::d1(THREADS),
        );
        self.release_buffers(&bufs);
        result
    }

    unsafe fn try_rope_device(
        &self,
        input: &DmaBuf,
        pos: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<()> {
        ensure!(!self.pipe_rope.is_null(), "rope pipeline not compiled");
        let x_len = input.len() / 4;
        // x is [num_heads, head_dim]: rotate every head, not only head 0.
        let pairs = x_len / 2;
        if head_dim == 0 || pairs == 0 {
            return Ok(());
        }

        let mut bufs: Vec<*mut c_void> = Vec::with_capacity(5);
        bufs.push(
            self.wrap_pointer(input.as_ptr() as *mut u8, pairs * 8)
                .context("wrap rope input")?,
        );
        bufs.push(
            self.uniform_bytes(&(head_dim as u32).to_le_bytes())
                .context("wrap head_dim")?,
        );
        bufs.push(
            self.uniform_bytes(&(pos as u32).to_le_bytes())
                .context("wrap pos")?,
        );
        bufs.push(
            self.uniform_bytes(&(pairs as u32).to_le_bytes())
                .context("wrap pairs")?,
        );
        bufs.push(
            self.uniform_bytes(&theta.to_le_bytes())
                .context("wrap theta")?,
        );

        const THREADS: usize = 128;
        let groups = (pairs + THREADS - 1) / THREADS;
        let result = self.dispatch(
            self.pipe_rope,
            &bufs,
            MtlSize::d1(groups.max(1)),
            MtlSize::d1(THREADS),
        );
        self.release_buffers(&bufs);
        result
    }

    unsafe fn try_silu_mul_device(
        &self,
        gate: &DmaBuf,
        up: &DmaBuf,
        output: &DmaBuf,
        len: usize,
    ) -> Result<()> {
        ensure!(!self.pipe_silu.is_null(), "silu_mul pipeline not compiled");
        let n = len
            .min(gate.len() / 4)
            .min(up.len() / 4)
            .min(output.len() / 4);
        if n == 0 {
            return Ok(());
        }
        let bytes = n * 4;

        let mut bufs: Vec<*mut c_void> = Vec::with_capacity(4);
        bufs.push(
            self.wrap_pointer(gate.as_ptr() as *mut u8, bytes)
                .context("wrap gate")?,
        );
        bufs.push(
            self.wrap_pointer(up.as_ptr() as *mut u8, bytes)
                .context("wrap up")?,
        );
        bufs.push(
            self.wrap_pointer(output.as_ptr() as *mut u8, bytes)
                .context("wrap output")?,
        );
        bufs.push(
            self.uniform_bytes(&(n as u32).to_le_bytes())
                .context("wrap len")?,
        );

        const THREADS: usize = 128;
        let groups = (n + THREADS - 1) / THREADS;
        let result = self.dispatch(
            self.pipe_silu,
            &bufs,
            MtlSize::d1(groups.max(1)),
            MtlSize::d1(THREADS),
        );
        self.release_buffers(&bufs);
        result
    }
}

impl Drop for NativeMetal {
    fn drop(&mut self) {
        unsafe {
            // Pipelines and library are +1 (new* convention); device was
            // explicitly retained. Release each exactly once.
            for p in [
                self.pipe_rms,
                self.pipe_rope,
                self.pipe_silu,
                self.library,
                self.device,
            ] {
                if !p.is_null() {
                    (self.objc_release)(p);
                }
            }
        }
    }
}

pub struct MetalBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
    /// Native MSL pipelines (None on non-macOS or when init/compile failed).
    native: Option<NativeMetal>,
}

unsafe impl Send for MetalBackend {}
unsafe impl Sync for MetalBackend {}

impl MetalBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        let lib = unsafe { Library::new(metal_lib_name()) }.context("Metal framework not found")?;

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

        // Best-effort: native MSL fused kernels. Any failure leaves the handles
        // null and the fused ops transparently use the host fallback.
        let native = NativeMetal::try_init();
        if native.is_none() {
            tracing::info!("Metal native fused kernels unavailable; fused ops use host fallback");
        }

        tracing::info!(device = device_id, name = %device_name, "Metal backend initialized");
        Ok(Self {
            lib,
            ctx: Mutex::new(ctx),
            device_id,
            device_name,
            native,
        })
    }

    fn ctx(&self) -> u64 {
        *self.ctx.lock().unwrap()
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
        let result = unsafe {
            copy_fn(
                self.ctx(),
                device.as_ptr() as u64,
                host.as_ptr(),
                host.len(),
            )
        };
        if result != 0 {
            anyhow::bail!("Metal copy H2D failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        let copy_fn: Symbol<unsafe extern "C" fn(u64, *mut u8, u64, usize) -> i32> =
            unsafe { self.lib.get(b"nve_metal_copy_d2h") }?;
        let result = unsafe {
            copy_fn(
                self.ctx(),
                host.as_mut_ptr(),
                device.as_ptr() as u64,
                host.len(),
            )
        };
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
        let gemm_fn: Symbol<unsafe extern "C" fn(u64, i32, i32, i32, u64, u64, u64) -> i32> =
            unsafe { self.lib.get(b"nve_metal_gemm_f32") }?;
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
        input: &DmaBuf,
        weight: &DmaBuf,
        output: &DmaBuf,
        len: usize,
        eps: f32,
    ) -> Result<()> {
        if let Some(native) = &self.native {
            match unsafe { native.try_rms_norm_device(input, weight, output, len, eps) } {
                Ok(()) => return Ok(()),
                Err(e) => tracing::warn!(
                    "Metal rms_norm_f32 native kernel unavailable/failed ({}); using host fallback",
                    e
                ),
            }
        } else {
            tracing::warn!("Metal native kernels unavailable; rms_norm_f32 using host fallback");
        }
        self.host_rms_norm(input, weight, output, len, eps)
    }

    fn rope_f32(&self, input: &DmaBuf, pos: usize, head_dim: usize, theta: f32) -> Result<()> {
        if let Some(native) = &self.native {
            match unsafe { native.try_rope_device(input, pos, head_dim, theta) } {
                Ok(()) => return Ok(()),
                Err(e) => tracing::warn!(
                    "Metal rope_f32 native kernel unavailable/failed ({}); using host fallback",
                    e
                ),
            }
        } else {
            tracing::warn!("Metal native kernels unavailable; rope_f32 using host fallback");
        }
        self.host_rope(input, pos, head_dim, theta)
    }

    fn silu_mul_f32(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()> {
        if let Some(native) = &self.native {
            match unsafe { native.try_silu_mul_device(gate, up, output, len) } {
                Ok(()) => return Ok(()),
                Err(e) => tracing::warn!(
                    "Metal silu_mul_f32 native kernel unavailable/failed ({}); using host fallback",
                    e
                ),
            }
        } else {
            tracing::warn!("Metal native kernels unavailable; silu_mul_f32 using host fallback");
        }
        self.host_silu_mul(gate, up, output, len)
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
    fn rope_source_rotates_every_head() {
        assert!(MSL_ROPE.contains("uint freq_i = i % head_dim"));
    }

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

    // Compile-only / no-GPU checks: the embedded MSL declares all three kernels
    // with 1-D `thread_position_in_grid` addressing.
    #[test]
    fn test_embedded_msl_sources() {
        for (src, name) in [
            (MSL_RMS_NORM, "rms_norm_f32"),
            (MSL_ROPE, "rope_f32"),
            (MSL_SILU_MUL, "silu_mul_f32"),
        ] {
            assert!(src.contains("#include <metal_stdlib>"));
            assert!(src.contains("kernel void"));
            assert!(src.contains(name));
            assert!(src.contains("thread_position_in_grid"));
            assert!(src.contains("[[buffer(0)]]"));
        }
        assert!(MSL_RMS_NORM.contains("rsqrt"));
        assert!(MSL_ROPE.contains("pow(theta"));
        assert!(MSL_SILU_MUL.contains("exp(-g)"));
    }

    #[test]
    fn test_host_fallback_byte_helpers() {
        let vals = [1.0f32, -2.5, 3.25, f32::NAN];
        let bytes = f32_to_bytes(&vals);
        let back = bytes_to_f32(&bytes);
        assert_eq!(back.len(), vals.len());
        for (a, b) in vals.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // The fallback math is delegated to novium-virt-kernels, so it matches the
    // CPU semantics by construction. These checks pin the expected values.
    #[test]
    fn test_host_fallback_math() {
        // rmsnorm: x = [3, 4], w = [1, 1], eps = 0.
        let inv = 1.0f32 / (25.0f32 / 2.0f32).sqrt();
        let mut x = [3.0f32, 4.0f32];
        novium_virt_kernels::rmsnorm_inplace(&mut x, &[1.0, 1.0], 0.0);
        assert!((x[0] - 3.0 * inv).abs() < 1e-5);
        assert!((x[1] - 4.0 * inv).abs() < 1e-5);

        // silu_mul: out[i] = gate[i] / (1 + exp(-gate[i])) * up[i].
        let gate = [0.0f32, 1.0f32];
        let up = [2.0f32, 3.0f32];
        let mut out = [0.0f32; 2];
        novium_virt_kernels::silu_mul_into(&mut out, &gate, &up);
        assert!(out[0].abs() < 1e-6);
        let sig1 = 1.0 / (1.0 + (-1.0f32).exp());
        assert!((out[1] - sig1 * 3.0).abs() < 1e-5);

        // rope: head_dim = 2, pos = 1, theta = 1 -> angle = 1 rad for pair 0.
        let mut r = [1.0f32, 0.0f32];
        novium_virt_kernels::rope_inplace(&mut r, 2, 1, 1.0);
        assert!((r[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((r[1] - 1.0f32.sin()).abs() < 1e-5);
    }
}
