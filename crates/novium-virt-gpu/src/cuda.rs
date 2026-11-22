//! CUDA backend via dynamic loading of libcuda.so.1 / nvcuda.dll.
//! Builds without CUDA installed; fails gracefully at runtime if unavailable.
//!
//! `rms_norm_f32`, `rope_f32`, `silu_mul_f32` and `paged_attention_f32` run as
//! REAL device kernels via runtime PTX JIT (`cuModuleLoadData` +
//! `cuModuleGetFunction` + `cuLaunchKernel`).
//! No `nvcc` and no CUDA SDK are required: the PTX is embedded below and JIT-ed
//! by the driver. Kernels are compiled for `sm_50` (Maxwell, e.g. GTX 960M) so
//! they load on compute-capability 5.0 devices with the CUDA 12.9 driver.
//! If any step fails (driver missing, JIT error, launch error,
//! sync error) the op falls back to the exact same host kernels used by
//! `novium-virt-kernels` (D2H -> CPU -> H2D) and logs a warning. These ops never
//! silently succeed without doing the computation. `cuCtxGetCurrent` is not
//! needed because this backend creates and keeps its own primary context.
//!
//! Integrated / shared-memory devices (detected by name from
//! [`crate::dispatch::is_integrated`]) prefer `cuMemAllocManaged` unified
//! memory: the allocation is backed by system RAM and the same pointer is
//! valid on host and device, so no dedicated VRAM copy is required. The symbol
//! is optional; any failure falls back to `cuMemAlloc_v2`. Shared buffers are
//! copied with a synchronising host memcpy (see `copy_h2d`/`copy_d2h`), which is
//! correct for managed pointers even though it looks like a plain RAM write.

use crate::backend::{BackendType, ComputeBackend};
use crate::buffer::DmaBuf;
use anyhow::{Context, Result};
use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// Optional multi-architecture fatbin built by `make -C cxx/cuda` (CUDA 12.9).
/// The driver picks the native cubin for the current GPU; the embedded PTX
/// below stays as the fallback and is the only path in default builds.
#[cfg(feature = "cuda-fatbin")]
const CUDA_FATBIN: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../cxx/cuda/kernels.fatbin"
));

// ---------------------------------------------------------------------------
// Embedded PTX (compiled by the CUDA driver at load time; no nvcc required).
// sm_50 targets the Maxwell GTX 960M (compute capability 5.0). Maxwell is
// deprecated but still JIT-supported by the CUDA 12.9 driver; PTX is not
// backward compatible, so sm_52 PTX would fail to load on this GPU.
// ---------------------------------------------------------------------------

/// One thread per row. Thread `row` reduces that row's sum of squares, then
/// writes `out[i] = in[i] * rsqrt(sum/n + eps) * weight[i]`, which is exactly
/// `novium_virt_kernels::rmsnorm_inplace`. Trailing elements (when `len` is not
/// a multiple of the row width) are copied through by thread 0.
const PTX_RMS_NORM: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry rms_norm_f32(
    .param .u64 p_in,
    .param .u64 p_weight,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .u32 p_weight_len,
    .param .u32 p_rows,
    .param .u32 p_total,
    .param .f32 p_eps
)
{
    .reg .f32   %f<16>;
    .reg .u32   %r<20>;
    .reg .u64   %rd<20>;
    .reg .pred  %p<8>;

    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_weight];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r5, [p_n];
    ld.param.u32 %r6, [p_weight_len];
    ld.param.u32 %r7, [p_rows];
    ld.param.u32 %r8, [p_total];
    ld.param.f32 %f1, [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;      // row = global thread id

    setp.ge.u32 %p0, %r4, %r7;
    @%p0 bra L_exit;                     // surplus threads do nothing

    mul.lo.u32 %r10, %r4, %r5;           // row * n (elements)
    cvt.u64.u32 %rd4, %r10;
    mul.lo.u64 %rd5, %rd4, 4;            // byte offset
    add.u64 %rd6, %rd1, %rd5;            // in  + row offset
    add.u64 %rd7, %rd3, %rd5;            // out + row offset

    // Pass 1: sum of squares over the row.
    mov.f32 %f2, 0f00000000;
    mov.u32 %r9, 0;
L_sum:
    setp.ge.u32 %p1, %r9, %r5;
    @%p1 bra L_sum_end;
    cvt.u64.u32 %rd9, %r9;
    mul.lo.u64 %rd10, %rd9, 4;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.f32 %f3, [%rd11];
    mul.f32 %f4, %f3, %f3;
    add.f32 %f2, %f2, %f4;
    add.u32 %r9, %r9, 1;
    bra L_sum;
L_sum_end:

    // inv = rsqrt(sum / n + eps) == 1.0 / sqrt(...) in rmsnorm_inplace.
    cvt.rn.f32.u32 %f5, %r5;
    div.rn.f32 %f6, %f2, %f5;
    add.f32 %f7, %f6, %f1;
    rsqrt.approx.f32 %f8, %f7;

    // Pass 2: out[i] = in[i] * inv * weight[i] (missing weight == 1.0).
    mov.u32 %r9, 0;
L_wr:
    setp.ge.u32 %p2, %r9, %r5;
    @%p2 bra L_wr_end;
    cvt.u64.u32 %rd9, %r9;
    mul.lo.u64 %rd10, %rd9, 4;
    add.u64 %rd11, %rd6, %rd10;
    add.u64 %rd12, %rd7, %rd10;
    ld.global.f32 %f3, [%rd11];
    mul.f32 %f9, %f3, %f8;
    setp.lt.u32 %p3, %r9, %r6;
    @%p3 add.u64 %rd13, %rd2, %rd10;
    @%p3 ld.global.f32 %f10, [%rd13];
    @!%p3 mov.f32 %f10, 0f3f800000;
    mul.f32 %f11, %f9, %f10;
    st.global.f32 [%rd12], %f11;
    add.u32 %r9, %r9, 1;
    bra L_wr;
L_wr_end:

    // Trailing elements (rows*n .. total) are copied by thread 0.
    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra L_exit;
    mul.lo.u32 %r11, %r7, %r5;
    mov.u32 %r12, %r11;
L_tail:
    setp.ge.u32 %p6, %r12, %r8;
    @%p6 bra L_exit;
    cvt.u64.u32 %rd14, %r12;
    mul.lo.u64 %rd15, %rd14, 4;
    add.u64 %rd16, %rd1, %rd15;
    add.u64 %rd17, %rd3, %rd15;
    ld.global.f32 %f12, [%rd16];
    st.global.f32 [%rd17], %f12;
    add.u32 %r12, %r12, 1;
    bra L_tail;
L_exit:
    ret;
}
"#;

/// One thread per (token, pair): rotate adjacent pairs (i, i+1) by
/// `angle = pos * pow(theta, -i/head_dim)`, matching `rope_inplace`.
const PTX_ROPE: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry rope_f32(
    .param .u64 p_x,
    .param .u32 p_head_dim,
    .param .u32 p_pos,
    .param .u32 p_pairs,
    .param .f32 p_theta
)
{
    .reg .f32   %f<20>;
    .reg .u32   %r<16>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<4>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r1, [p_head_dim];
    ld.param.u32 %r2, [p_pos];
    ld.param.u32 %r3, [p_pairs];
    ld.param.f32 %f1, [p_theta];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;      // pair index
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_exit;

    shl.b32 %r8, %r7, 1;                 // global i = 2 * pair
    rem.u32 %r15, %r8, %r1;              // frequency index within this head
    cvt.rn.f32.u32 %f2, %r15;
    cvt.rn.f32.u32 %f3, %r1;
    div.rn.f32 %f4, %f2, %f3;            // (i % head_dim) / head_dim
    neg.f32 %f4, %f4;
    lg2.approx.f32 %f5, %f1;             // log2(theta)
    mul.f32 %f6, %f5, %f4;
    ex2.approx.f32 %f7, %f6;             // theta^(-i/head_dim)
    cvt.rn.f32.u32 %f8, %r2;             // pos
    mul.f32 %f9, %f8, %f7;               // angle

    cos.approx.f32 %f10, %f9;
    sin.approx.f32 %f11, %f9;

    mul.lo.u32 %r9, %r8, 4;
    cvt.u64.u32 %rd2, %r9;
    add.u64 %rd3, %rd1, %rd2;            // &x[i]
    add.u64 %rd4, %rd3, 4;               // &x[i+1]
    ld.global.f32 %f12, [%rd3];          // x0
    ld.global.f32 %f13, [%rd4];          // x1

    mul.f32 %f14, %f12, %f10;            // x0*c
    mul.f32 %f15, %f13, %f11;            // x1*s
    sub.f32 %f16, %f14, %f15;
    mul.f32 %f14, %f12, %f11;            // x0*s
    mul.f32 %f15, %f13, %f10;            // x1*c
    add.f32 %f17, %f14, %f15;
    st.global.f32 [%rd3], %f16;
    st.global.f32 [%rd4], %f17;
L_exit:
    ret;
}
"#;

/// One thread per element: `out[i] = silu(gate[i]) * up[i]` where
/// `silu(z) = z / (1 + exp(-z))`, matching `silu_mul_into`.
const PTX_SILU_MUL: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry silu_mul_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_len
)
{
    .reg .f32   %f<12>;
    .reg .u32   %r<12>;
    .reg .u64   %rd<10>;
    .reg .pred  %p<2>;

    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_up];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_len];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_exit;

    mul.lo.u32 %r8, %r7, 4;
    cvt.u64.u32 %rd4, %r8;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];           // gate
    ld.global.f32 %f2, [%rd6];           // up

    neg.f32 %f3, %f1;
    mul.f32 %f4, %f3, 0f3FB8AA3B;        // -gate * log2(e)
    ex2.approx.f32 %f5, %f4;             // exp(-gate)
    add.f32 %f6, %f5, 0f3f800000;
    rcp.approx.f32 %f7, %f6;             // sigmoid(gate)
    mul.f32 %f8, %f1, %f7;               // silu(gate)
    mul.f32 %f9, %f8, %f2;               // silu(gate) * up
    st.global.f32 [%rd7], %f9;
L_exit:
    ret;
}
"#;

/// Paged-attention decode: one thread per query head, online (streaming)
/// softmax over logical tokens `0..=pos`.
///
/// Physical K/V layout is `((block * tpb + tok) * kv_dim + head_off + d)` f32,
/// where `block = block_table[tok / tpb]` (a u32 index in device memory) and
/// `head_off = (h / kv_mul) * head_dim` with `kv_mul = num_heads / num_kv_heads`
/// (contiguous GQA groups). The running, unnormalized
/// output accumulator lives in `out[h * head_dim ..]`, which this thread owns
/// exclusively; it is zeroed first and divided by the running sum `l` at the
/// end. This keeps O(head_dim) workspace per thread without needing a
/// compile-time-sized local array. Non-finite scores and short/missing
/// physical blocks are skipped, matching `novium_virt_kernels`.
const PTX_PAGED_ATTENTION: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry paged_attention_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_table,
    .param .u64 p_out,
    .param .u32 p_tpb,
    .param .u32 p_kv_dim,
    .param .u32 p_head_dim,
    .param .u32 p_num_heads,
    .param .u32 p_num_kv_heads,
    .param .u32 p_pos,
    .param .u32 p_table_len,
    .param .u32 p_kv_len,
    .param .f32 p_scale
)
{
    .reg .f32   %f<13>;
    .reg .u32   %r<24>;
    .reg .u64   %rd<14>;
    .reg .pred  %p<12>;

    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_k];
    ld.param.u64 %rd3, [p_v];
    ld.param.u64 %rd4, [p_table];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r1, [p_tpb];
    ld.param.u32 %r2, [p_kv_dim];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.u32 %r4, [p_num_heads];
    ld.param.u32 %r5, [p_num_kv_heads];
    ld.param.u32 %r6, [p_pos];
    ld.param.u32 %r7, [p_table_len];
    ld.param.u32 %r8, [p_kv_len];
    ld.param.f32 %f1, [p_scale];

    mov.u32 %r0, %ctaid.x;                  // h = head index
    setp.ge.u32 %p0, %r0, %r4;
    @%p0 bra L_exit;

    div.u32 %r23, %r4, %r5;                 // kv_mul = num_heads / num_kv_heads
    max.u32 %r23, %r23, 1;                  // kv_mul >= 1
    div.u32 %r9, %r0, %r23;                 // kv_head = h / kv_mul (contiguous GQA groups)
    mul.lo.u32 %r10, %r9, %r3;              // head_off = kv_head * head_dim

    mul.lo.u32 %r11, %r0, %r3;              // h * head_dim
    cvt.u64.u32 %rd12, %r11;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd6, %rd1, %rd12;              // &q[h * head_dim]
    add.u64 %rd7, %rd5, %rd12;              // &out[h * head_dim]

    // Zero the accumulator (which lives in out).
    mov.u32 %r12, 0;
L_zero:
    setp.ge.u32 %p1, %r12, %r3;
    @%p1 bra L_zero_end;
    cvt.u64.u32 %rd12, %r12;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd12, %rd7, %rd12;
    st.global.f32 [%rd12], 0f00000000;
    add.u32 %r12, %r12, 1;
    bra L_zero;
L_zero_end:

    mov.f32 %f2, 0fFF800000;                // m = -inf
    mov.f32 %f3, 0f00000000;                // l = 0

    // Walk logical blocks; t = block_idx * tpb + tok, no integer division.
    mov.u32 %r13, 0;                        // block_idx
L_outer:
    mul.lo.u32 %r14, %r13, %r1;             // t_start
    setp.gt.u32 %p2, %r14, %r6;
    @%p2 bra L_done;
    setp.ge.u32 %p3, %r13, %r7;             // block_idx >= table_len
    @%p3 bra L_done;

    cvt.u64.u32 %rd12, %r13;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd12, %rd4, %rd12;
    ld.global.u32 %r15, [%rd12];            // physical block index

    mov.u32 %r16, 0;                        // tok
L_inner:
    add.u32 %r17, %r14, %r16;               // t
    setp.gt.u32 %p4, %r17, %r6;             // t > pos
    @%p4 bra L_outer_next;
    setp.ge.u32 %p5, %r16, %r1;             // tok >= tpb
    @%p5 bra L_outer_next;

    mad.lo.u32 %r18, %r15, %r1, %r16;       // phys * tpb + tok
    mul.lo.u32 %r19, %r18, %r2;             // * kv_dim
    add.u32 %r19, %r19, %r10;               // + head_off  (base)
    add.u32 %r20, %r19, %r3;                // base + head_dim
    setp.gt.u32 %p6, %r20, %r8;             // end > kv_len
    @%p6 bra L_tok_next;

    // score = dot(q_row, k[base..base+head_dim]) * scale
    mov.f32 %f7, 0f00000000;
    mov.u32 %r12, 0;
L_dot:
    setp.ge.u32 %p7, %r12, %r3;
    @%p7 bra L_dot_end;
    cvt.u64.u32 %rd12, %r12;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd8, %rd6, %rd12;
    ld.global.f32 %f8, [%rd8];              // q[d]

    add.u32 %r21, %r19, %r12;
    cvt.u64.u32 %rd12, %r21;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd9, %rd2, %rd12;
    ld.global.f32 %f9, [%rd9];              // k[base + d]

    fma.rn.f32 %f7, %f8, %f9, %f7;
    add.u32 %r12, %r12, 1;
    bra L_dot;
L_dot_end:
    mul.f32 %f7, %f7, %f1;

    // Skip non-finite scores (NaN or +/- inf).
    setp.neu.f32 %p8, %f7, %f7;
    setp.eq.f32 %p9, %f7, 0f7F800000;
    setp.eq.f32 %p10, %f7, 0fFF800000;
    or.pred %p8, %p8, %p9;
    or.pred %p8, %p8, %p10;
    @%p8 bra L_tok_next;

    max.f32 %f4, %f2, %f7;                  // m_new = max(m, score)

    sub.f32 %f5, %f2, %f4;                  // m - m_new (<= 0)
    mul.f32 %f5, %f5, 0f3FB8AA3B;           // * log2(e)
    ex2.approx.f32 %f5, %f5;                // alpha = exp(m - m_new)

    sub.f32 %f6, %f7, %f4;                  // score - m_new (<= 0)
    mul.f32 %f6, %f6, 0f3FB8AA3B;
    ex2.approx.f32 %f6, %f6;                // p = exp(score - m_new)

    // if (alpha != 1 && l > 0) acc[d] *= alpha
    setp.ne.f32 %p9, %f5, 0f3F800000;
    setp.gt.f32 %p10, %f3, 0f00000000;
    and.pred %p9, %p9, %p10;
    @!%p9 bra L_acc_done;
    mov.u32 %r12, 0;
L_accscale:
    setp.ge.u32 %p7, %r12, %r3;
    @%p7 bra L_acc_done;
    cvt.u64.u32 %rd12, %r12;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd11, %rd7, %rd12;
    ld.global.f32 %f11, [%rd11];
    mul.f32 %f11, %f11, %f5;
    st.global.f32 [%rd11], %f11;
    add.u32 %r12, %r12, 1;
    bra L_accscale;
L_acc_done:

    // acc[d] += p * v[base + d]
    mov.u32 %r12, 0;
L_accum:
    setp.ge.u32 %p7, %r12, %r3;
    @%p7 bra L_accum_end;
    add.u32 %r22, %r19, %r12;
    cvt.u64.u32 %rd12, %r22;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd10, %rd3, %rd12;
    ld.global.f32 %f10, [%rd10];            // v[base + d]

    cvt.u64.u32 %rd12, %r12;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd11, %rd7, %rd12;
    ld.global.f32 %f11, [%rd11];
    fma.rn.f32 %f11, %f6, %f10, %f11;
    st.global.f32 [%rd11], %f11;
    add.u32 %r12, %r12, 1;
    bra L_accum;
L_accum_end:

    fma.rn.f32 %f3, %f3, %f5, %f6;          // l = l * alpha + p
    mov.f32 %f2, %f4;                       // m = m_new

L_tok_next:
    add.u32 %r16, %r16, 1;
    bra L_inner;

L_outer_next:
    add.u32 %r13, %r13, 1;
    bra L_outer;

L_done:
    setp.gt.f32 %p10, %f3, 0f00000000;
    @!%p10 bra L_exit;
    rcp.approx.f32 %f12, %f3;               // 1 / l
    mov.u32 %r12, 0;
L_norm:
    setp.ge.u32 %p7, %r12, %r3;
    @%p7 bra L_norm_end;
    cvt.u64.u32 %rd12, %r12;
    mul.lo.u64 %rd12, %rd12, 4;
    add.u64 %rd11, %rd7, %rd12;
    ld.global.f32 %f11, [%rd11];
    mul.f32 %f11, %f11, %f12;
    st.global.f32 [%rd11], %f11;
    add.u32 %r12, %r12, 1;
    bra L_norm;
L_norm_end:

L_exit:
    ret;
}
"#;

/// Elementwise `out[i] = a[i] + b[i]` (residual connections).
const PTX_ADD_F32: &str = r#"
.version 7.0
.target sm_50
.address_size 64
.visible .entry add_f32(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_n
)
{
    .reg .f32 %f<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_exit;
    cvt.u64.u32 %rd4, %r5;
    mul.lo.u64 %rd4, %rd4, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;
L_exit:
    ret;
}
"#;

/// One thread per output row: `y[row] = dot(weight[row], x)`.
/// Weight elements are f16 (GGUF weights converted once on the host); both the
/// input vector and output are f32. `cvt.f32.f16` is exact and available on
/// sm_50, so no fp16 arithmetic capability is required.
const PTX_MATVEC_F16: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry matvec_f16_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
)
{
    .reg .f32   %f<8>;
    .reg .b16   %h<2>;
    .reg .u32   %r<16>;
    .reg .u64   %rd<16>;
    .reg .pred  %p<4>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;      // row
    setp.ge.u32 %p0, %r6, %r1;
    @%p0 bra L_exit;

    mul.lo.u32 %r7, %r6, %r2;            // row * k
    cvt.u64.u32 %rd4, %r7;
    mul.lo.u64 %rd4, %rd4, 2;            // f16 byte offset
    add.u64 %rd5, %rd1, %rd4;            // &w[row, 0]
    mov.f32 %f1, 0f00000000;
    mov.u32 %r8, 0;
L_loop:
    setp.lt.u32 %p1, %r8, %r2;
    @!%p1 bra L_done;
    cvt.u64.u32 %rd6, %r8;
    mul.lo.u64 %rd6, %rd6, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f2, [%rd7];           // x[i]
    cvt.u64.u32 %rd8, %r8;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.b16 %h1, [%rd9];           // w[row, i] as f16
    cvt.f32.f16 %f3, %h1;
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r8, %r8, 1;
    bra L_loop;
L_done:
    cvt.u64.u32 %rd10, %r6;
    mul.lo.u64 %rd10, %rd10, 4;
    add.u64 %rd11, %rd3, %rd10;
    st.global.f32 [%rd11], %f1;
L_exit:
    ret;
}
"#;

/// Coalesced GEMV: one warp per output row, lanes stride across the input
/// dimension so consecutive lanes read consecutive f16 weights. This is the
/// decode hot path — the scalar one-thread-per-row kernel wastes ~16x the
/// bandwidth because each lane reads a different 2 KB row.
const PTX_MATVEC_F16_WARP: &str = r#"
.version 7.0
.target sm_50
.address_size 64
.visible .entry matvec_f16_warp(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
)
{
    .reg .f32 %f<8>;
    .reg .b16 %h<2>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<16>;
    .reg .pred %p<4>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;                 // lane
    shr.u32 %r5, %r3, 5;                  // warp in block
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r7, %r6, 2;                  // blockIdx * 4 warps
    add.u32 %r8, %r7, %r5;                // output row
    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra L_exit;

    mul.lo.u32 %r9, %r8, %r2;             // row * k
    cvt.u64.u32 %rd4, %r9;
    shl.b64 %rd4, %rd4, 1;                // byte offset into f16 weights
    add.u64 %rd5, %rd1, %rd4;             // &w[row, 0]
    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;                      // base index
L_loop:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra L_reduce;
    add.u32 %r11, %r10, %r4;              // base + lane
    setp.ge.u32 %p2, %r11, %r2;
    @%p2 bra L_next;
    cvt.u64.u32 %rd6, %r11;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.b16 %h1, [%rd7];
    cvt.f32.f16 %f2, %h1;
    cvt.u64.u32 %rd8, %r11;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f3, [%rd9];
    fma.rn.f32 %f1, %f2, %f3, %f1;
L_next:
    add.u32 %r10, %r10, 32;
    bra L_loop;
L_reduce:
    mov.u32 %r20, 0xffffffff;
    mov.u32 %r21, 16;
L_shfl:
    shfl.sync.down.b32 %f4, %f1, %r21, 31, %r20;
    add.f32 %f1, %f1, %f4;
    shr.u32 %r21, %r21, 1;
    setp.ne.u32 %p3, %r21, 0;
    @%p3 bra L_shfl;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_exit;
    cvt.u64.u32 %rd10, %r8;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;
    st.global.f32 [%rd11], %f1;
L_exit:
    ret;
}
"#;

/// Vectorized variant: each lane loads a 32-bit word = two f16 weights, so a
/// warp streams 128 B per instruction instead of 64 B with one scalar load.
const PTX_MATVEC_F16_WARP2: &str = r#"
.version 7.0
.target sm_50
.address_size 64
.visible .entry matvec_f16_warp2(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_k
)
{
    .reg .f32 %f<10>;
    .reg .b16 %h<4>;
    .reg .b32 %w<2>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<16>;
    .reg .pred %p<6>;

    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_k];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;
    shr.u32 %r5, %r3, 5;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r7, %r6, 2;
    add.u32 %r8, %r7, %r5;
    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra L_exit;

    mul.lo.u32 %r9, %r8, %r2;
    cvt.u64.u32 %rd4, %r9;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd5, %rd1, %rd4;
    shr.u32 %r22, %r2, 1;                  // k / 2 words per row
    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;
L_loop:
    setp.ge.u32 %p1, %r10, %r22;
    @%p1 bra L_reduce;
    add.u32 %r11, %r10, %r4;               // word index
    setp.ge.u32 %p2, %r11, %r22;
    @%p2 bra L_next;
    cvt.u64.u32 %rd6, %r11;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.b32 %w1, [%rd7];
    mov.b32 {%h1, %h2}, %w1;
    cvt.f32.f16 %f2, %h1;
    cvt.f32.f16 %f3, %h2;
    shl.b32 %r12, %r11, 1;
    cvt.u64.u32 %rd8, %r12;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f4, [%rd9];
    add.u64 %rd10, %rd9, 4;
    ld.global.f32 %f5, [%rd10];
    fma.rn.f32 %f1, %f2, %f4, %f1;
    fma.rn.f32 %f1, %f3, %f5, %f1;
L_next:
    add.u32 %r10, %r10, 32;
    bra L_loop;
L_reduce:
    mov.u32 %r20, 0xffffffff;
    mov.u32 %r21, 16;
L_shfl:
    shfl.sync.down.b32 %f6, %f1, %r21, 31, %r20;
    add.f32 %f1, %f1, %f6;
    shr.u32 %r21, %r21, 1;
    setp.ne.u32 %p3, %r21, 0;
    @%p3 bra L_shfl;
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_exit;
    cvt.u64.u32 %rd11, %r8;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd3, %rd11;
    st.global.f32 [%rd12], %f1;
L_exit:
    ret;
}
"#;

/// nvcc-compiled sm_50 cubin for the 4-bit GEMV (CUDA C source in
/// `cxx/cuda/fused_kernels.cu` / handoff worktree). Embedding the cubin avoids
/// PTX JIT quirks on Maxwell while keeping the no-toolkit build.
const Q4_GEMV_CUBIN: &[u8] = &[
    0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01, 0x01, 0x33, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0xbe, 0x00, 0x78, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xc0, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x12, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x32, 0x05, 0x32, 0x00, 0x40, 0x00, 0x38, 0x00, 0x03, 0x00, 0x40, 0x00, 0x09, 0x00, 0x01, 0x00,
    0x00, 0x2e, 0x73, 0x68, 0x73, 0x74, 0x72, 0x74, 0x61, 0x62, 0x00, 0x2e, 0x73, 0x74, 0x72, 0x74,
    0x61, 0x62, 0x00, 0x2e, 0x73, 0x79, 0x6d, 0x74, 0x61, 0x62, 0x00, 0x2e, 0x73, 0x79, 0x6d, 0x74,
    0x61, 0x62, 0x5f, 0x73, 0x68, 0x6e, 0x64, 0x78, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x75, 0x66, 0x74,
    0x2e, 0x65, 0x6e, 0x74, 0x72, 0x79, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x69, 0x6e, 0x66, 0x6f, 0x00,
    0x2e, 0x74, 0x65, 0x78, 0x74, 0x2e, 0x6d, 0x61, 0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f,
    0x66, 0x33, 0x32, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x69, 0x6e, 0x66, 0x6f, 0x2e, 0x6d, 0x61, 0x74,
    0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33, 0x32, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x73,
    0x68, 0x61, 0x72, 0x65, 0x64, 0x2e, 0x6d, 0x61, 0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f,
    0x66, 0x33, 0x32, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74,
    0x32, 0x2e, 0x6d, 0x61, 0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33, 0x32, 0x00,
    0x2e, 0x6e, 0x76, 0x2e, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x30, 0x2e, 0x6d, 0x61,
    0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33, 0x32, 0x00, 0x00, 0x2e, 0x73, 0x68,
    0x73, 0x74, 0x72, 0x74, 0x61, 0x62, 0x00, 0x2e, 0x73, 0x74, 0x72, 0x74, 0x61, 0x62, 0x00, 0x2e,
    0x73, 0x79, 0x6d, 0x74, 0x61, 0x62, 0x00, 0x2e, 0x73, 0x79, 0x6d, 0x74, 0x61, 0x62, 0x5f, 0x73,
    0x68, 0x6e, 0x64, 0x78, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x75, 0x66, 0x74, 0x2e, 0x65, 0x6e, 0x74,
    0x72, 0x79, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x69, 0x6e, 0x66, 0x6f, 0x00, 0x6d, 0x61, 0x74, 0x76,
    0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33, 0x32, 0x00, 0x2e, 0x74, 0x65, 0x78, 0x74, 0x2e,
    0x6d, 0x61, 0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33, 0x32, 0x00, 0x2e, 0x6e,
    0x76, 0x2e, 0x69, 0x6e, 0x66, 0x6f, 0x2e, 0x6d, 0x61, 0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34,
    0x5f, 0x66, 0x33, 0x32, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x73, 0x68, 0x61, 0x72, 0x65, 0x64, 0x2e,
    0x6d, 0x61, 0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33, 0x32, 0x00, 0x2e, 0x6e,
    0x76, 0x2e, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x32, 0x2e, 0x6d, 0x61, 0x74, 0x76,
    0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33, 0x32, 0x00, 0x5f, 0x5f, 0x6f, 0x63, 0x67, 0x5f,
    0x63, 0x6f, 0x6e, 0x73, 0x74, 0x00, 0x2e, 0x6e, 0x76, 0x2e, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61,
    0x6e, 0x74, 0x30, 0x2e, 0x6d, 0x61, 0x74, 0x76, 0x65, 0x63, 0x5f, 0x71, 0x34, 0x5f, 0x66, 0x33,
    0x32, 0x00, 0x5f, 0x70, 0x61, 0x72, 0x61, 0x6d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4e, 0x00, 0x00, 0x00, 0x03, 0x00, 0x08, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x92, 0x00, 0x00, 0x00, 0x03, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xba, 0x00, 0x00, 0x00, 0x03, 0x00, 0x07, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x12, 0x10, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x2f, 0x08, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x20, 0x00, 0x00, 0x00, 0x04, 0x23, 0x08, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x12, 0x08, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x11, 0x08, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x37, 0x04, 0x00, 0x78, 0x00, 0x00, 0x00,
    0x01, 0x30, 0x00, 0x00, 0x01, 0x2a, 0x00, 0x00, 0x04, 0x0a, 0x08, 0x00, 0x03, 0x00, 0x00, 0x00,
    0x40, 0x01, 0x20, 0x00, 0x03, 0x19, 0x20, 0x00, 0x04, 0x17, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x1c, 0x00, 0x00, 0xf0, 0x11, 0x00, 0x04, 0x17, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x03, 0x00, 0x18, 0x00, 0x00, 0xf0, 0x11, 0x00, 0x04, 0x17, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x10, 0x00, 0x00, 0xf0, 0x21, 0x00, 0x04, 0x17, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x08, 0x00, 0x00, 0xf0, 0x21, 0x00, 0x04, 0x17, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x21, 0x00, 0x03, 0x1b, 0xff, 0x00, 0x04, 0x1d, 0x04, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x04, 0x1c, 0x08, 0x00, 0x58, 0x00, 0x00, 0x00, 0xe8, 0x0d, 0x00, 0x00,
    0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xf6, 0x07, 0x20, 0xe2, 0x00, 0xfc, 0x1c, 0x00, 0x01, 0x00, 0x87, 0x00, 0x80, 0x07, 0x98, 0x4c,
    0x05, 0x00, 0x57, 0x02, 0x00, 0x00, 0xc8, 0xf0, 0x00, 0x00, 0x17, 0x02, 0x00, 0x00, 0xc8, 0xf0,
    0xf1, 0x0f, 0xc2, 0xfe, 0x42, 0xd8, 0x1f, 0x00, 0x02, 0x05, 0x27, 0x00, 0x80, 0x7f, 0x10, 0x4f,
    0x00, 0x05, 0x27, 0x00, 0x00, 0x00, 0x00, 0x4e, 0x05, 0x05, 0x27, 0x00, 0x18, 0x00, 0x30, 0x5b,
    0xed, 0x07, 0x40, 0xfd, 0x00, 0xf4, 0x1f, 0x00, 0x07, 0x05, 0x67, 0x05, 0x80, 0x03, 0x6c, 0x4b,
    0x00, 0x0f, 0x07, 0x00, 0x00, 0x00, 0xb0, 0x50, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xe3,
    0xf1, 0x07, 0x20, 0xfe, 0x40, 0xd0, 0x1f, 0x00, 0x00, 0x00, 0x77, 0x05, 0x80, 0x07, 0x98, 0x4c,
    0x02, 0x05, 0x47, 0x05, 0x00, 0x81, 0xd7, 0x4b, 0x0f, 0x00, 0xf7, 0x0f, 0x80, 0x07, 0x98, 0x5c,
    0xf1, 0x07, 0xa0, 0xfe, 0x00, 0xb4, 0x1f, 0x00, 0x00, 0x00, 0x57, 0x00, 0x00, 0x00, 0x28, 0x38,
    0x03, 0x05, 0x57, 0x05, 0x80, 0x7f, 0x17, 0x1a, 0x07, 0x00, 0xf7, 0x0f, 0x80, 0x03, 0x6b, 0x5b,
    0xfd, 0x07, 0x20, 0xfe, 0xc0, 0xc4, 0x1f, 0x08, 0x0f, 0x00, 0x08, 0xd1, 0x00, 0x00, 0x40, 0xe2,
    0x04, 0x05, 0x07, 0x00, 0x80, 0x7f, 0x00, 0x5b, 0x06, 0x05, 0x07, 0x00, 0xa8, 0x7f, 0x00, 0x5b,
    0xf1, 0x07, 0x26, 0xfe, 0x00, 0xcc, 0x1f, 0x00, 0x07, 0x00, 0x57, 0x00, 0x80, 0x7f, 0x00, 0x5b,
    0x08, 0x00, 0x57, 0x00, 0x88, 0x7f, 0x00, 0x5b, 0x0a, 0xf0, 0x47, 0x01, 0x00, 0x00, 0x00, 0x01,
    0xe1, 0x07, 0x20, 0xfe, 0xc0, 0xc4, 0x1f, 0x00, 0x04, 0x05, 0x67, 0x00, 0x18, 0x02, 0x30, 0x5b,
    0x07, 0x00, 0x57, 0x00, 0x80, 0x03, 0x28, 0x5b, 0x05, 0x00, 0x57, 0x00, 0x88, 0x7f, 0x20, 0x5b,
    0xf3, 0x07, 0x40, 0xfe, 0x40, 0xc4, 0x1f, 0x00, 0x06, 0xf0, 0x47, 0x01, 0x00, 0x00, 0x00, 0x01,
    0x09, 0x04, 0x47, 0x01, 0x80, 0x7f, 0x00, 0x36, 0x05, 0x07, 0x87, 0x00, 0xa0, 0x02, 0xc0, 0x5c,
    0xe1, 0x07, 0x20, 0xfe, 0x40, 0xc4, 0x1f, 0x08, 0x07, 0x04, 0x67, 0x00, 0x88, 0x7f, 0x00, 0x5b,
    0x08, 0x04, 0xa7, 0x00, 0x88, 0x7f, 0x20, 0x5b, 0x06, 0x04, 0x47, 0x01, 0x80, 0x7f, 0x00, 0x36,
    0xf2, 0x07, 0x62, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0x09, 0x04, 0x47, 0x01, 0x80, 0x04, 0x28, 0x36,
    0x0a, 0x05, 0x47, 0x01, 0x80, 0x7f, 0x00, 0x36, 0x06, 0x04, 0x47, 0x01, 0x10, 0x03, 0x20, 0x36,
    0xe1, 0x07, 0x20, 0xfe, 0x00, 0xcc, 0x1f, 0x00, 0x04, 0x09, 0x77, 0x00, 0x20, 0x04, 0xc0, 0x5c,
    0x09, 0x00, 0xf7, 0x0f, 0x80, 0x07, 0x98, 0x5c, 0x05, 0x05, 0x47, 0x01, 0x10, 0x05, 0x20, 0x36,
    0xf3, 0x07, 0x20, 0xfe, 0x00, 0xd4, 0x1f, 0x00, 0x06, 0x06, 0x07, 0x05, 0x00, 0x80, 0x10, 0x4c,
    0x04, 0x04, 0x57, 0x00, 0x00, 0x00, 0x10, 0x5c, 0x05, 0x00, 0x37, 0x05, 0x80, 0x07, 0x98, 0x4c,
    0xe1, 0x07, 0x20, 0xfe, 0x00, 0xd4, 0x1f, 0x00, 0x07, 0x04, 0x17, 0x05, 0x00, 0x08, 0x10, 0x4c,
    0x06, 0x06, 0x87, 0x00, 0x00, 0x00, 0x10, 0x1c, 0x04, 0x00, 0x27, 0x05, 0x80, 0x07, 0x98, 0x4c,
    0xf6, 0x07, 0x00, 0xfe, 0x00, 0xc4, 0x1e, 0x00, 0x07, 0xff, 0x77, 0x00, 0x00, 0x08, 0x10, 0x5c,
    0x09, 0x09, 0x17, 0x00, 0x00, 0x00, 0x00, 0x1c, 0x16, 0x06, 0xc7, 0xff, 0xff, 0xaf, 0xd4, 0xee,
    0xb1, 0x07, 0x20, 0xf6, 0x00, 0xc4, 0x1e, 0x00, 0x0a, 0x06, 0x87, 0xff, 0xff, 0xaf, 0xd2, 0xee,
    0x1c, 0x04, 0x07, 0x00, 0x00, 0xa0, 0xd4, 0xee, 0x0d, 0x04, 0x47, 0x00, 0x00, 0xa0, 0xd4, 0xee,
    0xb1, 0x07, 0x20, 0xf6, 0x00, 0xc4, 0x1e, 0x00, 0x08, 0x04, 0x87, 0x00, 0x00, 0xa0, 0xd4, 0xee,
    0x0c, 0x04, 0xc7, 0x00, 0x00, 0xa0, 0xd4, 0xee, 0x0b, 0x04, 0x07, 0x01, 0x00, 0xa0, 0xd4, 0xee,
    0xb1, 0x07, 0x20, 0xf6, 0x00, 0xc4, 0x1e, 0x00, 0x10, 0x06, 0x07, 0x00, 0x00, 0xa0, 0xd4, 0xee,
    0x11, 0x04, 0x47, 0x01, 0x00, 0xa0, 0xd4, 0xee, 0x18, 0x04, 0x87, 0x01, 0x00, 0xa0, 0xd4, 0xee,
    0xb1, 0x07, 0x20, 0xf6, 0x00, 0xc4, 0x1e, 0x00, 0x19, 0x04, 0xc7, 0x01, 0x00, 0xa0, 0xd4, 0xee,
    0x12, 0x04, 0x07, 0x02, 0x00, 0xa0, 0xd4, 0xee, 0x13, 0x04, 0x47, 0x02, 0x00, 0xa0, 0xd4, 0xee,
    0xf3, 0x07, 0x00, 0xfe, 0x40, 0xc4, 0x1f, 0x00, 0x00, 0x00, 0xb7, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0xff, 0x16, 0x87, 0x00, 0x00, 0x30, 0x40, 0x38, 0x0a, 0x06, 0xa7, 0x00, 0x00, 0x00, 0xa8, 0x5c,
    0xe1, 0x07, 0x60, 0xff, 0x40, 0xc8, 0x1f, 0x08, 0x15, 0x16, 0xf7, 0x00, 0x00, 0x00, 0x00, 0x04,
    0x14, 0x16, 0x47, 0x00, 0x00, 0x00, 0x28, 0x38, 0x15, 0x16, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xf0, 0x07, 0x22, 0xe2, 0x00, 0xc4, 0x1f, 0x08, 0xff, 0x16, 0x07, 0x08, 0x00, 0x30, 0x40, 0x38,
    0x15, 0x2a, 0x57, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x17, 0x16, 0x47, 0x40, 0x00, 0x00, 0x00, 0x38,
    0xf1, 0x07, 0x42, 0xfd, 0x00, 0xc0, 0x1f, 0x00, 0xff, 0x16, 0x07, 0x80, 0x00, 0x30, 0x41, 0x38,
    0x1b, 0x16, 0x07, 0x00, 0x01, 0x00, 0x01, 0x38, 0x17, 0x14, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xb1, 0x07, 0x00, 0xfe, 0x01, 0xc4, 0x1e, 0x00, 0x14, 0x04, 0x87, 0x02, 0x00, 0xa0, 0xd4, 0xee,
    0x0e, 0x0a, 0x57, 0x01, 0x00, 0x00, 0x68, 0x5c, 0x15, 0x04, 0xc7, 0x02, 0x00, 0xa0, 0xd4, 0xee,
    0xf0, 0x07, 0x20, 0xe2, 0x00, 0xb4, 0x1f, 0x00, 0x1a, 0x16, 0x87, 0x00, 0x00, 0x00, 0x28, 0x38,
    0x17, 0x2a, 0x77, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x07, 0x1b, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37,
    0xf3, 0x07, 0x20, 0xfe, 0x00, 0x84, 0x1f, 0x00, 0x00, 0x00, 0xc7, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0x0e, 0x0e, 0xc7, 0x01, 0x80, 0x07, 0x80, 0x59, 0x0f, 0x16, 0x87, 0x40, 0x00, 0x00, 0x00, 0x38,
    0xf2, 0x07, 0x00, 0xfe, 0x40, 0xc4, 0x1c, 0x00, 0x0f, 0x1a, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x1a, 0x16, 0xc7, 0x00, 0x00, 0x00, 0x28, 0x38, 0x0f, 0x2a, 0xf7, 0x00, 0x00, 0x00, 0xb8, 0x5c,
    0xf1, 0x07, 0x02, 0xfe, 0x01, 0xd0, 0x1e, 0x00, 0x1c, 0x16, 0xc7, 0x40, 0x00, 0x00, 0x00, 0x38,
    0x1b, 0x0a, 0x77, 0x01, 0x00, 0x00, 0x68, 0x5c, 0x17, 0x04, 0x07, 0x03, 0x00, 0xa0, 0xd4, 0xee,
    0xf1, 0x07, 0x20, 0xfc, 0x00, 0xb0, 0x1f, 0x00, 0x1c, 0x1a, 0x88, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xff, 0x16, 0x07, 0x00, 0x08, 0x30, 0x40, 0x4c, 0x1a, 0x16, 0x07, 0x01, 0x00, 0x00, 0x28, 0x38,
    0xf3, 0x07, 0x00, 0xfe, 0x00, 0x44, 0x1c, 0x00, 0x00, 0x00, 0xb7, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0x0e, 0x1b, 0xd7, 0x00, 0x00, 0x07, 0x80, 0x59, 0x0d, 0x2a, 0xc7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xf0, 0x17, 0x20, 0xfe, 0x00, 0xd4, 0x1f, 0x00, 0x1b, 0x0a, 0xf7, 0x00, 0x00, 0x00, 0x68, 0x5c,
    0x0f, 0x04, 0x47, 0x03, 0x00, 0xa0, 0xd4, 0xee, 0x1d, 0x16, 0x07, 0x41, 0x00, 0x00, 0x00, 0x38,
    0xf0, 0x07, 0x20, 0xf6, 0x00, 0x88, 0x1f, 0x00, 0x0e, 0x1b, 0x87, 0x00, 0x00, 0x07, 0x80, 0x59,
    0x08, 0x06, 0x47, 0x00, 0x00, 0xa0, 0xd4, 0xee, 0x1d, 0x1a, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x31, 0x07, 0x00, 0xfe, 0x01, 0xc4, 0x1e, 0x00, 0x1d, 0x2a, 0xd7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x1b, 0x0a, 0xd7, 0x00, 0x00, 0x00, 0x68, 0x5c, 0x0d, 0x04, 0x87, 0x03, 0x00, 0xa0, 0xd4, 0xee,
    0xed, 0x07, 0x60, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0xff, 0x16, 0x17, 0x00, 0x08, 0x30, 0x40, 0x4c,
    0x00, 0x00, 0xc7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x0c, 0x1b, 0xc7, 0x00, 0x00, 0x07, 0x80, 0x59,
    0xf0, 0x17, 0xc0, 0xfe, 0x00, 0xc0, 0x1f, 0x00, 0x1a, 0x0a, 0xd7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x00, 0x00, 0xb7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x1a, 0x1a, 0xb7, 0x00, 0x00, 0x06, 0x80, 0x59,
    0xb1, 0x07, 0x20, 0xfc, 0x00, 0xd4, 0x1f, 0x08, 0x0c, 0x04, 0xc7, 0x03, 0x00, 0xa0, 0xd4, 0xee,
    0x0b, 0x16, 0x47, 0x01, 0x00, 0x00, 0x28, 0x38, 0x1c, 0x16, 0x47, 0x41, 0x00, 0x00, 0x00, 0x38,
    0xf0, 0x07, 0x40, 0xf6, 0x00, 0xc0, 0x1f, 0x08, 0x1c, 0x0b, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x0b, 0x04, 0x07, 0x04, 0x00, 0xa0, 0xd4, 0xee, 0xff, 0x16, 0x27, 0x00, 0x08, 0x30, 0x40, 0x4c,
    0x11, 0x07, 0x20, 0xfe, 0x40, 0xec, 0x1f, 0x08, 0x1c, 0x2a, 0xc7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x0e, 0x16, 0x87, 0x01, 0x00, 0x00, 0x28, 0x38, 0x1b, 0x16, 0x87, 0x41, 0x00, 0x00, 0x00, 0x38,
    0xf0, 0x07, 0x40, 0xf6, 0x00, 0xc0, 0x1f, 0x08, 0x1b, 0x0e, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x0e, 0x04, 0x47, 0x04, 0x00, 0xa0, 0xd4, 0xee, 0x07, 0x16, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37,
    0x31, 0x07, 0x20, 0xfc, 0x00, 0xec, 0x3f, 0x08, 0x1b, 0x2a, 0xb7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x1d, 0x16, 0xc7, 0x01, 0x00, 0x00, 0x28, 0x38, 0x1f, 0x0a, 0xc7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf0, 0x07, 0x60, 0xfe, 0x00, 0xc0, 0x1f, 0x08, 0x1d, 0x1d, 0x88, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x00, 0x00, 0xb7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0xff, 0x10, 0x87, 0x00, 0x00, 0x30, 0x40, 0x38,
    0x11, 0x07, 0x20, 0xfe, 0x00, 0xc4, 0x5f, 0x00, 0x1d, 0x2a, 0xd7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x11, 0x1f, 0x17, 0x01, 0x00, 0x0d, 0x80, 0x59, 0x16, 0x0a, 0xb7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xe5, 0x07, 0xa0, 0xfe, 0x00, 0xc8, 0x1f, 0x08, 0x1a, 0x10, 0xf7, 0x00, 0x00, 0x00, 0x00, 0x04,
    0x16, 0x16, 0x87, 0x01, 0x80, 0x08, 0x80, 0x59, 0x1a, 0x10, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xf0, 0x07, 0x22, 0xe6, 0x00, 0xc4, 0x3f, 0x00, 0xff, 0x10, 0x07, 0x08, 0x00, 0x30, 0x40, 0x38,
    0x11, 0x2a, 0xa7, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x18, 0x0a, 0xd7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf1, 0x07, 0x22, 0xfc, 0x00, 0xc4, 0x1f, 0x08, 0xff, 0x10, 0x07, 0x80, 0x00, 0x30, 0x41, 0x38,
    0x1b, 0x10, 0x47, 0x00, 0x00, 0x00, 0x28, 0x38, 0x1d, 0x10, 0x07, 0x00, 0x01, 0x00, 0x01, 0x38,
    0xf8, 0x07, 0x62, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0x1c, 0x10, 0x47, 0x40, 0x00, 0x00, 0x00, 0x38,
    0x00, 0x00, 0xa7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x19, 0x18, 0x97, 0x01, 0x00, 0x0b, 0x80, 0x59,
    0xf1, 0x07, 0x20, 0xfc, 0x00, 0xc0, 0x5f, 0x00, 0x16, 0x10, 0x87, 0x00, 0x00, 0x00, 0x28, 0x38,
    0x1c, 0x1b, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04, 0x1b, 0x0a, 0x17, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xb1, 0x07, 0x00, 0xfe, 0x00, 0x44, 0x1c, 0x00, 0x11, 0x04, 0x87, 0x04, 0x00, 0xa0, 0xd4, 0xee,
    0x07, 0x1d, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37, 0x18, 0x2a, 0xc7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xf2, 0x07, 0x42, 0xff, 0x00, 0xcc, 0x1f, 0x00, 0x1a, 0x10, 0x87, 0x40, 0x00, 0x00, 0x00, 0x38,
    0x1a, 0x16, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04, 0x00, 0x00, 0xa7, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0xf0, 0x07, 0x20, 0xe6, 0x00, 0xc0, 0x1f, 0x08, 0x16, 0x1b, 0x27, 0x01, 0x80, 0x0c, 0x80, 0x59,
    0x19, 0x2a, 0xa7, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x1b, 0x10, 0xc7, 0x00, 0x00, 0x00, 0x28, 0x38,
    0xb1, 0x07, 0xa0, 0xfc, 0x00, 0xc8, 0x1f, 0x00, 0x12, 0x04, 0xc7, 0x04, 0x00, 0xa0, 0xd4, 0xee,
    0x1d, 0x10, 0xc7, 0x40, 0x00, 0x00, 0x00, 0x38, 0x1d, 0x1b, 0x88, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xf0, 0x0f, 0x22, 0xe2, 0x00, 0xc4, 0x1f, 0x00, 0x18, 0x0a, 0x87, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x1d, 0x2a, 0xd7, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0xff, 0x10, 0x07, 0x00, 0x08, 0x30, 0x40, 0x4c,
    0xfa, 0x17, 0x60, 0xfe, 0x00, 0x84, 0x1f, 0x00, 0x19, 0x0a, 0x97, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x00, 0x00, 0xa7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x13, 0x18, 0x37, 0x01, 0x00, 0x0b, 0x80, 0x59,
    0xf1, 0x07, 0xa2, 0xfe, 0x40, 0xc8, 0x1f, 0x00, 0x16, 0x10, 0x07, 0x01, 0x00, 0x00, 0x28, 0x38,
    0x18, 0x10, 0x07, 0x41, 0x00, 0x00, 0x00, 0x38, 0x18, 0x16, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xf0, 0x07, 0x22, 0xe6, 0x00, 0xc4, 0x1f, 0x00, 0xff, 0x10, 0x17, 0x00, 0x08, 0x30, 0x40, 0x4c,
    0x18, 0x2a, 0x87, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x1a, 0x10, 0x47, 0x01, 0x00, 0x00, 0x28, 0x38,
    0xe1, 0x0f, 0x20, 0xfe, 0x40, 0xc4, 0x1f, 0x08, 0x1b, 0x0a, 0xd7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x0f, 0x10, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37, 0x1d, 0x10, 0xc7, 0x01, 0x00, 0x00, 0x28, 0x38,
    0xfb, 0x17, 0x40, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0x1c, 0x0a, 0x87, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x1d, 0x1d, 0x89, 0xff, 0xff, 0xff, 0x2f, 0x04, 0x1d, 0x2a, 0xd7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xf3, 0x07, 0x00, 0xfe, 0x00, 0xc4, 0x02, 0x00, 0x00, 0x00, 0x87, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0x16, 0x19, 0x47, 0x01, 0x80, 0x09, 0x80, 0x59, 0x13, 0x06, 0x87, 0x00, 0x00, 0xa0, 0xd4, 0xee,
    0xf0, 0x07, 0x20, 0xf6, 0x00, 0x88, 0x1f, 0x00, 0x19, 0x10, 0x47, 0x41, 0x00, 0x00, 0x00, 0x38,
    0x14, 0x04, 0x07, 0x05, 0x00, 0xa0, 0xd4, 0xee, 0x19, 0x1a, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xf0, 0x07, 0x42, 0xe6, 0x00, 0xc0, 0x1f, 0x00, 0xff, 0x10, 0x27, 0x00, 0x08, 0x30, 0x40, 0x4c,
    0x19, 0x2a, 0x97, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x1a, 0x1b, 0x57, 0x01, 0x00, 0x0b, 0x80, 0x59,
    0xb1, 0x07, 0x20, 0xfe, 0x40, 0xe4, 0x1f, 0x00, 0x16, 0x04, 0x47, 0x05, 0x00, 0xa0, 0xd4, 0xee,
    0x15, 0x10, 0x87, 0x01, 0x00, 0x00, 0x28, 0x38, 0x1b, 0x10, 0x87, 0x41, 0x00, 0x00, 0x00, 0x38,
    0xf0, 0x07, 0x20, 0xf6, 0x00, 0xcc, 0x1f, 0x00, 0x1b, 0x15, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x15, 0x04, 0x87, 0x05, 0x00, 0xa0, 0xd4, 0xee, 0x00, 0x00, 0xb7, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0xf0, 0x07, 0x20, 0xf6, 0x00, 0xc0, 0x5f, 0x00, 0x1a, 0x1c, 0x77, 0x01, 0x00, 0x0d, 0x80, 0x59,
    0x17, 0x04, 0xc7, 0x05, 0x00, 0xa0, 0xd4, 0xee, 0x1c, 0x0a, 0x97, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x31, 0x07, 0x60, 0xfe, 0x00, 0x88, 0x1f, 0x00, 0x18, 0x2a, 0xb7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x00, 0x00, 0xa7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0xff, 0x08, 0x87, 0x00, 0x00, 0x30, 0x40, 0x38,
    0xf0, 0x07, 0x20, 0xf6, 0x00, 0xc4, 0x5f, 0x00, 0x1a, 0x1c, 0xf7, 0x00, 0x00, 0x0d, 0x80, 0x59,
    0x0f, 0x04, 0x07, 0x06, 0x00, 0xa0, 0xd4, 0xee, 0x18, 0x0a, 0x87, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf1, 0x07, 0x22, 0xfe, 0x40, 0xcc, 0x1f, 0x08, 0xff, 0x08, 0x07, 0x08, 0x00, 0x30, 0x41, 0x38,
    0x1c, 0x08, 0xf7, 0x00, 0x00, 0x00, 0x00, 0x04, 0x10, 0x08, 0x47, 0x00, 0x00, 0x00, 0x28, 0x38,
    0xf0, 0x07, 0x80, 0xf6, 0x00, 0x88, 0x1f, 0x00, 0x1a, 0x18, 0xd7, 0x00, 0x00, 0x0d, 0x80, 0x59,
    0x0d, 0x04, 0x47, 0x06, 0x00, 0xa0, 0xd4, 0xee, 0x1c, 0x08, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x31, 0x07, 0x20, 0xfe, 0x00, 0xc0, 0x1f, 0x00, 0x1c, 0x2a, 0xc7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x18, 0x08, 0x47, 0x40, 0x00, 0x00, 0x00, 0x38, 0x18, 0x10, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xb1, 0x07, 0x00, 0xfe, 0x40, 0xcc, 0x1f, 0x00, 0x10, 0x04, 0x87, 0x06, 0x00, 0xa0, 0xd4, 0xee,
    0x19, 0x0a, 0xd7, 0x01, 0x00, 0x00, 0x68, 0x5c, 0x00, 0x00, 0xb7, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0x53, 0x07, 0x00, 0xfe, 0x00, 0xc4, 0x1e, 0x00, 0x18, 0x2a, 0x87, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x19, 0x19, 0xc7, 0x00, 0x00, 0x0d, 0x80, 0x59, 0x0c, 0x04, 0xc7, 0x06, 0x00, 0xa0, 0xd4, 0xee,
    0xe1, 0x17, 0x20, 0xfe, 0x40, 0xd0, 0x9f, 0x00, 0x1a, 0x0a, 0xc7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xff, 0x08, 0x07, 0x80, 0x00, 0x30, 0x41, 0x38, 0x1b, 0x0a, 0x87, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf0, 0x07, 0x20, 0xf6, 0x00, 0xd8, 0x1f, 0x00, 0x19, 0x1a, 0xb7, 0x00, 0x80, 0x0c, 0x80, 0x59,
    0x0b, 0x04, 0x07, 0x07, 0x00, 0xa0, 0xd4, 0xee, 0x1a, 0x08, 0x07, 0x00, 0x01, 0x00, 0x01, 0x38,
    0xed, 0x07, 0x60, 0xfe, 0x00, 0xc0, 0x1f, 0x00, 0x07, 0x1a, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37,
    0x00, 0x00, 0xc7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x1a, 0x1b, 0xe7, 0x00, 0x80, 0x0c, 0x80, 0x59,
    0xb1, 0x07, 0x20, 0xfc, 0x00, 0xc4, 0x1f, 0x08, 0x19, 0x04, 0x47, 0x07, 0x00, 0xa0, 0xd4, 0xee,
    0x0e, 0x08, 0x87, 0x00, 0x00, 0x00, 0x28, 0x38, 0x1b, 0x08, 0x87, 0x40, 0x00, 0x00, 0x00, 0x38,
    0xf4, 0x07, 0x02, 0xfe, 0x00, 0xc8, 0x1e, 0x00, 0x18, 0x08, 0xc7, 0x00, 0x00, 0x00, 0x28, 0x38,
    0x1b, 0x0e, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04, 0x0e, 0x04, 0x87, 0x07, 0x00, 0xa0, 0xd4, 0xee,
    0xf0, 0x07, 0x22, 0xe6, 0x00, 0xc0, 0x1f, 0x00, 0x1d, 0x08, 0xc7, 0x40, 0x00, 0x00, 0x00, 0x38,
    0x1b, 0x2a, 0xb7, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x1d, 0x18, 0x88, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xb2, 0x02, 0x00, 0xfe, 0x00, 0xc4, 0x1d, 0x00, 0x18, 0x04, 0xc7, 0x07, 0x00, 0xa0, 0xd4, 0xee,
    0xff, 0x08, 0x07, 0x00, 0x08, 0x30, 0x40, 0x4c, 0x1d, 0x2a, 0xd7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xe1, 0x17, 0x20, 0xfe, 0x40, 0xc4, 0x1f, 0x08, 0x1c, 0x0a, 0xb7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x1e, 0x08, 0x07, 0x41, 0x00, 0x00, 0x00, 0x38, 0xff, 0x08, 0x27, 0x00, 0x08, 0x30, 0x41, 0x4c,
    0xec, 0x07, 0x60, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0x1f, 0x08, 0x87, 0x41, 0x00, 0x00, 0x00, 0x38,
    0x00, 0x00, 0xe7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x11, 0x1c, 0x17, 0x01, 0x00, 0x0d, 0x80, 0x59,
    0xf1, 0x07, 0xa0, 0xfc, 0x08, 0xc4, 0x1f, 0x00, 0x1a, 0x08, 0x07, 0x01, 0x00, 0x00, 0x28, 0x38,
    0x1c, 0x0a, 0xd7, 0x01, 0x00, 0x00, 0x68, 0x5c, 0x1e, 0x1a, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xed, 0x07, 0x60, 0xfe, 0x00, 0xc4, 0x1c, 0x00, 0xff, 0x08, 0x17, 0x00, 0x08, 0x30, 0x40, 0x4c,
    0x00, 0x00, 0xd7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x1b, 0x2a, 0xe7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xf1, 0x07, 0x20, 0xfe, 0x40, 0x84, 0x1f, 0x00, 0x12, 0x1c, 0x27, 0x01, 0x80, 0x08, 0x80, 0x59,
    0x11, 0x08, 0x47, 0x01, 0x00, 0x00, 0x28, 0x38, 0x1c, 0x08, 0x87, 0x01, 0x00, 0x00, 0x28, 0x38,
    0xf5, 0x07, 0x22, 0xfe, 0x00, 0xc8, 0x1f, 0x00, 0x1a, 0x08, 0x47, 0x41, 0x00, 0x00, 0x00, 0x38,
    0x1f, 0x1c, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04, 0x1a, 0x11, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x71, 0x07, 0x20, 0xfe, 0x40, 0xc0, 0x5f, 0x00, 0x11, 0x2a, 0xa7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x07, 0x08, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37, 0x1d, 0x0a, 0xb7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0x31, 0x07, 0x20, 0xfc, 0x00, 0xe8, 0x1f, 0x09, 0x1b, 0x2a, 0xf7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x08, 0x08, 0xc7, 0x01, 0x00, 0x00, 0x28, 0x38, 0x11, 0x0a, 0x17, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf2, 0x07, 0x20, 0xee, 0x00, 0xc4, 0x5f, 0x00, 0x08, 0x08, 0x88, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x08, 0x2a, 0x87, 0x00, 0x00, 0x00, 0xb8, 0x5c, 0x1b, 0x0a, 0xb7, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf6, 0x0f, 0x20, 0xfc, 0x00, 0xd8, 0x9f, 0x00, 0x06, 0x06, 0x47, 0x01, 0x00, 0x00, 0x10, 0x1c,
    0x07, 0xff, 0x77, 0x00, 0x00, 0x08, 0x10, 0x5c, 0x04, 0x04, 0x07, 0x08, 0x00, 0x00, 0x10, 0x1c,
    0xf7, 0x07, 0x60, 0xfe, 0x00, 0xc4, 0x1f, 0x08, 0x05, 0xff, 0x57, 0x00, 0x00, 0x08, 0x10, 0x5c,
    0x00, 0x00, 0xb7, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0xff, 0x13, 0x87, 0x00, 0x00, 0x30, 0x41, 0x38,
    0xf1, 0x07, 0x20, 0xfc, 0x00, 0xe8, 0x1f, 0x08, 0x1c, 0x13, 0xf7, 0x00, 0x00, 0x00, 0x00, 0x04,
    0x14, 0x1d, 0x47, 0x01, 0x00, 0x09, 0x80, 0x59, 0x1a, 0x13, 0x07, 0x00, 0x01, 0x00, 0x01, 0x38,
    0xf1, 0x07, 0xa2, 0xfd, 0x00, 0xcc, 0x1f, 0x00, 0x1c, 0x13, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xff, 0x13, 0x07, 0x08, 0x00, 0x30, 0x41, 0x38, 0x00, 0x00, 0xa7, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0xf0, 0x07, 0x20, 0xe2, 0x00, 0xc4, 0x1f, 0x08, 0x12, 0x11, 0x67, 0x01, 0x00, 0x0a, 0x80, 0x59,
    0x11, 0x2a, 0xc7, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0x14, 0x13, 0x47, 0x00, 0x00, 0x00, 0x28, 0x38,
    0xe1, 0x07, 0x80, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0x16, 0x13, 0x47, 0x40, 0x00, 0x00, 0x00, 0x38,
    0x07, 0x1a, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37, 0x16, 0x14, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xed, 0x07, 0x60, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0xff, 0x13, 0x07, 0x80, 0x00, 0x30, 0x41, 0x38,
    0x00, 0x00, 0x87, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x15, 0x1b, 0x57, 0x01, 0x00, 0x09, 0x80, 0x59,
    0xf1, 0x07, 0x02, 0xfe, 0x08, 0xc4, 0x1c, 0x00, 0x12, 0x13, 0x87, 0x00, 0x00, 0x00, 0x28, 0x38,
    0x1a, 0x0a, 0x87, 0x00, 0x00, 0x00, 0x68, 0x5c, 0x08, 0x2a, 0x67, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xe1, 0x07, 0x20, 0xfe, 0x40, 0xcc, 0x1f, 0x08, 0x1d, 0x13, 0xc7, 0x00, 0x00, 0x00, 0x28, 0x38,
    0x1b, 0x13, 0x87, 0x40, 0x00, 0x00, 0x00, 0x38, 0x14, 0x13, 0xc7, 0x40, 0x00, 0x00, 0x00, 0x38,
    0xf1, 0x07, 0x20, 0xfe, 0x01, 0xc8, 0x1f, 0x00, 0x15, 0x1a, 0x77, 0x01, 0x80, 0x0a, 0x80, 0x59,
    0x1a, 0x0a, 0x17, 0x01, 0x00, 0x00, 0x68, 0x5c, 0x14, 0x1d, 0x88, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0xf0, 0x07, 0x40, 0xfe, 0x00, 0xc0, 0x1f, 0x08, 0x1b, 0x12, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x14, 0x2a, 0x47, 0x01, 0x00, 0x00, 0xb8, 0x5c, 0xff, 0x13, 0x17, 0x00, 0x08, 0x30, 0x41, 0x4c,
    0x11, 0x07, 0xa0, 0xfd, 0x00, 0xcc, 0x1f, 0x00, 0x11, 0x2a, 0xb7, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xff, 0x13, 0x07, 0x00, 0x08, 0x30, 0x40, 0x4c, 0x00, 0x00, 0x67, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0xe1, 0x07, 0x20, 0xfe, 0x02, 0xc4, 0x1f, 0x08, 0x0f, 0x1a, 0xf7, 0x00, 0x80, 0x0a, 0x80, 0x59,
    0x12, 0x0a, 0x87, 0x00, 0x00, 0x00, 0x68, 0x5c, 0x16, 0x13, 0x47, 0x01, 0x00, 0x00, 0x28, 0x38,
    0xf1, 0x07, 0x62, 0xfe, 0x40, 0xc4, 0x1f, 0x00, 0x15, 0x13, 0x07, 0x01, 0x00, 0x00, 0x28, 0x38,
    0x08, 0x13, 0x47, 0x41, 0x00, 0x00, 0x00, 0x38, 0x0d, 0x12, 0xd7, 0x00, 0x80, 0x07, 0x80, 0x59,
    0xe1, 0x07, 0x40, 0xfe, 0x00, 0xc0, 0x3f, 0x00, 0x17, 0x13, 0x07, 0x41, 0x00, 0x00, 0x00, 0x38,
    0x08, 0x16, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04, 0x0f, 0x0a, 0x17, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf1, 0x07, 0x40, 0xfe, 0x00, 0xc0, 0x1f, 0x08, 0x08, 0x2a, 0x87, 0x00, 0x00, 0x00, 0xb8, 0x5c,
    0x17, 0x15, 0x80, 0xff, 0xff, 0xff, 0x2f, 0x04, 0xff, 0x13, 0x27, 0x00, 0x08, 0x30, 0x41, 0x4c,
    0x11, 0x07, 0xa0, 0xfd, 0x00, 0xcc, 0x1f, 0x00, 0x17, 0x2a, 0x77, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0x07, 0x13, 0xf7, 0xff, 0xff, 0x03, 0x69, 0x37, 0x00, 0x00, 0x47, 0x34, 0x00, 0x00, 0xf0, 0xf0,
    0xe1, 0x07, 0x20, 0xfe, 0x40, 0xc4, 0x1f, 0x00, 0x0d, 0x0f, 0x07, 0x01, 0x80, 0x06, 0x80, 0x59,
    0x10, 0x13, 0x87, 0x01, 0x00, 0x00, 0x28, 0x38, 0x0f, 0x0a, 0x47, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf1, 0x07, 0x82, 0xfe, 0x00, 0xc4, 0x1f, 0x00, 0x11, 0x13, 0x87, 0x41, 0x00, 0x00, 0x00, 0x38,
    0x13, 0x13, 0xc7, 0x01, 0x00, 0x00, 0x28, 0x38, 0x0c, 0x0f, 0xc7, 0x00, 0x80, 0x06, 0x80, 0x59,
    0xe2, 0x07, 0x00, 0xfe, 0x41, 0x44, 0x1c, 0x00, 0x11, 0x10, 0x81, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x0d, 0x0a, 0x77, 0x01, 0x00, 0x00, 0x68, 0x5c, 0x11, 0x2a, 0x17, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xf0, 0x07, 0x60, 0xfe, 0x00, 0xc8, 0x1c, 0x00, 0x13, 0x13, 0x88, 0xff, 0xff, 0xff, 0x2f, 0x04,
    0x00, 0x00, 0x27, 0x34, 0x00, 0x00, 0xf0, 0xf0, 0x13, 0x2a, 0x37, 0x01, 0x00, 0x00, 0xb8, 0x5c,
    0xf1, 0x07, 0x20, 0xfe, 0x00, 0x94, 0x1f, 0x00, 0x0b, 0x0d, 0xb7, 0x00, 0x00, 0x06, 0x80, 0x59,
    0x0c, 0x0a, 0x87, 0x00, 0x00, 0x00, 0x68, 0x5c, 0x07, 0x09, 0x07, 0x00, 0x80, 0x03, 0x6c, 0x5b,
    0xf1, 0x07, 0x20, 0xfe, 0x41, 0xd4, 0x5f, 0x00, 0x0b, 0x0c, 0x97, 0x01, 0x80, 0x05, 0x80, 0x59,
    0x08, 0x0a, 0x17, 0x01, 0x00, 0x00, 0x68, 0x5c, 0x0a, 0x0a, 0x37, 0x01, 0x00, 0x00, 0x68, 0x5c,
    0xf6, 0x07, 0x01, 0xfe, 0x00, 0xf4, 0x1f, 0x00, 0x0b, 0x08, 0xe7, 0x00, 0x80, 0x05, 0x80, 0x59,
    0x0f, 0x0a, 0x87, 0x01, 0x80, 0x05, 0x80, 0x59, 0x0f, 0x00, 0x08, 0x41, 0xff, 0x0f, 0x40, 0xe2,
    0xf1, 0x07, 0xe0, 0xfd, 0x00, 0x88, 0x1f, 0x00, 0x0f, 0x02, 0x07, 0x00, 0x00, 0x20, 0xdc, 0xee,
    0x00, 0x0f, 0x07, 0x00, 0x00, 0x00, 0xb0, 0x50, 0x00, 0x0f, 0x07, 0x00, 0x00, 0x00, 0xb0, 0x50,
    0xff, 0x07, 0xe0, 0xff, 0x00, 0x80, 0x1f, 0x00, 0x0f, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0xe3,
    0x0f, 0x00, 0x87, 0xff, 0xff, 0x0f, 0x40, 0xe2, 0x00, 0x0f, 0x07, 0x00, 0x00, 0x00, 0xb0, 0x50,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xbc, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0b, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xdd, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x13, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xe0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x78, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x37, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x58, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x54, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x88, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x88, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x84, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xa0, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x60, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x40, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x20,
    0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x06, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0xc0, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xa8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
    0x10, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x70, 0x0f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0xc0, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xa8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Qwen-style half-split RoPE: one thread per (head, i) with `i < head_dim/2`.
/// Pairs dimension `i` with `i + head_dim/2` inside every head, matching
/// `graph::attention::apply_rope_half_split`.
const PTX_ROPE_HALF_SPLIT: &str = r#"
.version 7.0
.target sm_50
.address_size 64

.visible .entry rope_half_split_f32(
    .param .u64 p_x,
    .param .u32 p_head_dim,
    .param .u32 p_pos,
    .param .u32 p_pairs,
    .param .f32 p_theta
)
{
    .reg .f32   %f<14>;
    .reg .u32   %r<20>;
    .reg .u64   %rd<12>;
    .reg .pred  %p<4>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u32 %r1, [p_head_dim];
    ld.param.u32 %r2, [p_pos];
    ld.param.u32 %r3, [p_pairs];
    ld.param.f32 %f1, [p_theta];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;      // pair index
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_exit;

    shr.u32 %r8, %r1, 1;                 // half = head_dim / 2
    div.u32 %r9, %r7, %r8;               // head
    mad.lo.u32 %r10, %r9, %r1, 0;        // head * head_dim
    rem.u32 %r11, %r7, %r8;              // i within half

    shl.b32 %r12, %r11, 1;               // 2 * i
    cvt.rn.f32.u32 %f2, %r12;
    cvt.rn.f32.u32 %f3, %r1;
    div.rn.f32 %f4, %f2, %f3;            // 2*i / head_dim
    neg.f32 %f4, %f4;
    lg2.approx.f32 %f5, %f1;             // log2(theta)
    mul.f32 %f6, %f5, %f4;
    ex2.approx.f32 %f7, %f6;             // theta^(-2i/head_dim)
    cvt.rn.f32.u32 %f8, %r2;             // pos
    mul.f32 %f9, %f8, %f7;               // angle
    cos.approx.f32 %f10, %f9;
    sin.approx.f32 %f11, %f9;

    add.u32 %r13, %r10, %r11;            // head*head_dim + i
    add.u32 %r14, %r13, %r8;             // + half
    cvt.u64.u32 %rd2, %r13;
    mul.lo.u64 %rd2, %rd2, 4;
    add.u64 %rd3, %rd1, %rd2;            // &x[i]
    cvt.u64.u32 %rd4, %r14;
    mul.lo.u64 %rd4, %rd4, 4;
    add.u64 %rd5, %rd1, %rd4;            // &x[i+half]
    ld.global.f32 %f6, [%rd3];           // x0
    ld.global.f32 %f7, [%rd5];           // x1

    mul.f32 %f8, %f6, %f10;              // x0 * c
    mul.f32 %f9, %f7, %f11;              // x1 * s
    sub.f32 %f12, %f8, %f9;              // new x0 = x0*c - x1*s
    mul.f32 %f8, %f7, %f10;              // x1 * c
    mul.f32 %f9, %f6, %f11;              // old x0 * s
    add.f32 %f13, %f8, %f9;              // new x1 = x1*c + x0*s
    st.global.f32 [%rd3], %f12;
    st.global.f32 [%rd5], %f13;
L_exit:
    ret;
}
"#;

pub struct CudaBackend {
    lib: Library,
    ctx: Mutex<u64>,
    device_id: i32,
    device_name: String,
    /// JIT-ed modules and their function handles, cached per kernel name.
    /// Loading PTX on every launch was the dominant decode bottleneck.
    modules: Mutex<HashMap<String, (u64, u64)>>,
    /// Synchronize after every launch (safe default). Full-device inference
    /// turns this off and syncs once per forward instead.
    sync_each: AtomicBool,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

impl CudaBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        let lib = unsafe { Library::new(cuda_lib_name()) }
            .context("CUDA library not found — is the NVIDIA driver installed?")?;

        let cu_init: Symbol<unsafe extern "C" fn(u32) -> i32> = unsafe { lib.get(b"cuInit") }?;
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

        // Report the actual compute capability so multi-GPU deployments can
        // confirm which architecture the driver selected for the kernels.
        let cu_get_attr: Option<Symbol<unsafe extern "C" fn(*mut i32, i32, i32) -> i32>> =
            unsafe { lib.get(b"cuDeviceGetAttribute") }.ok();
        let (mut cc_major, mut cc_minor) = (0i32, 0i32);
        let cc_major_ok = cu_get_attr
            .as_ref()
            .map(|f| unsafe { f(&mut cc_major, 75, dev) } == 0)
            .unwrap_or(false);
        let cc_minor_ok = cu_get_attr
            .as_ref()
            .map(|f| unsafe { f(&mut cc_minor, 76, dev) } == 0)
            .unwrap_or(false);

        let cu_ctx_create: Symbol<unsafe extern "C" fn(*mut u64, u32, i32) -> i32> =
            unsafe { lib.get(b"cuCtxCreate_v2") }?;
        let mut ctx = 0u64;
        let result = unsafe { cu_ctx_create(&mut ctx, 0, dev) };
        if result != 0 {
            anyhow::bail!("cuCtxCreate failed with error {}", result);
        }

        let arch = if cc_major_ok && cc_minor_ok {
            format!("sm_{}{}", cc_major, cc_minor)
        } else {
            "unknown".to_string()
        };
        tracing::info!(device = device_id, name = %device_name, arch = %arch, "CUDA backend initialized");
        Ok(Self {
            lib,
            ctx: Mutex::new(ctx),
            device_id,
            device_name,
            modules: Mutex::new(HashMap::new()),
            sync_each: AtomicBool::new(true),
        })
    }

    fn ctx(&self) -> u64 {
        *self.ctx.lock().unwrap()
    }

    /// Control per-launch synchronization. Disable for a batch of launches
    /// that are explicitly synchronized at the end (e.g. one decode step).
    pub fn set_sync_each(&self, sync: bool) {
        self.sync_each.store(sync, Ordering::Relaxed);
    }

    /// JIT-compile `ptx`, resolve `name` and launch it. `params` is the array
    /// of pointers to kernel arguments expected by `cuLaunchKernel` (a pointer
    /// argument is a pointer to the device pointer *value*). The module is
    /// synchronized and unloaded before returning so JIT/launch failures are
    /// surfaced to the caller and no module handle is leaked.
    unsafe fn launch_ptx_kernel(
        &self,
        ptx: &str,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &[*const c_void],
    ) -> Result<()> {
        let cu_module_load_data: Symbol<unsafe extern "C" fn(*mut u64, *const c_void) -> i32> =
            unsafe { self.lib.get(b"cuModuleLoadData") }?;
        let cu_module_get_function: Symbol<
            unsafe extern "C" fn(*mut u64, u64, *const std::os::raw::c_char) -> i32,
        > = unsafe { self.lib.get(b"cuModuleGetFunction") }?;
        let cu_launch_kernel: Symbol<
            unsafe extern "C" fn(
                u64,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                *mut c_void,
                *const *const c_void,
                *mut *const c_void,
            ) -> i32,
        > = unsafe { self.lib.get(b"cuLaunchKernel") }?;
        let cu_ctx_synchronize: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"cuCtxSynchronize") }?;
        // JIT once per kernel name, then reuse the module/function handles.
        let (module, function) = {
            let mut cache = self.modules.lock().unwrap();
            if let Some(&handles) = cache.get(name) {
                handles
            } else {
                let ptx_c =
                    std::ffi::CString::new(ptx).context("PTX source contains a NUL byte")?;
                let name_c = std::ffi::CString::new(name)?;
                let mut module = 0u64;

                // Prefer the native cubin for this GPU from the multi-arch fatbin.
                #[cfg(feature = "cuda-fatbin")]
                let fat_ok = {
                    let load_fat: Symbol<unsafe extern "C" fn(*mut u64, *const c_void) -> i32> =
                        unsafe { self.lib.get(b"cuModuleLoadFatBinary") }?;
                    let r = unsafe { load_fat(&mut module, CUDA_FATBIN.as_ptr() as *const c_void) };
                    if r != 0 {
                        tracing::warn!(
                            "cuModuleLoadFatBinary failed ({}); falling back to PTX JIT",
                            r
                        );
                        module = 0;
                    }
                    r == 0
                };
                #[cfg(not(feature = "cuda-fatbin"))]
                let fat_ok = false;

                if !fat_ok {
                    let r = unsafe {
                        cu_module_load_data(&mut module, ptx_c.as_ptr() as *const c_void)
                    };
                    if r != 0 {
                        anyhow::bail!("cuModuleLoadData({}) failed with error {}", name, r);
                    }
                }

                let mut function = 0u64;
                let r = unsafe { cu_module_get_function(&mut function, module, name_c.as_ptr()) };
                if r != 0 {
                    anyhow::bail!("cuModuleGetFunction({}) failed with error {}", name, r);
                }
                cache.insert(name.to_string(), (module, function));
                (module, function)
            }
        };
        let _ = module; // kept alive in the cache until Drop

        let r = unsafe {
            cu_launch_kernel(
                function,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                std::ptr::null_mut(), // default stream
                params.as_ptr(),
                std::ptr::null_mut(), // no extra args
            )
        };
        if r != 0 {
            anyhow::bail!("cuLaunchKernel({}) failed with error {}", name, r);
        }

        if self.sync_each.load(Ordering::Relaxed) {
            let sync = unsafe { cu_ctx_synchronize(self.ctx()) };
            if sync != 0 {
                anyhow::bail!("cuCtxSynchronize after {} failed with error {}", name, sync);
            }
        }
        Ok(())
    }

    /// Load an nvcc-compiled cubin (cached per kernel name) and launch it.
    unsafe fn launch_cubin_kernel(
        &self,
        image: &[u8],
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &[*const c_void],
    ) -> Result<()> {
        let load: Symbol<unsafe extern "C" fn(*mut u64, *const c_void) -> i32> =
            unsafe { self.lib.get(b"cuModuleLoadData") }?;
        let get_fn: Symbol<
            unsafe extern "C" fn(*mut u64, u64, *const std::os::raw::c_char) -> i32,
        > = unsafe { self.lib.get(b"cuModuleGetFunction") }?;
        let launch: Symbol<
            unsafe extern "C" fn(
                u64,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                *mut c_void,
                *const *const c_void,
                *mut *const c_void,
            ) -> i32,
        > = unsafe { self.lib.get(b"cuLaunchKernel") }?;
        let synchronize: Symbol<unsafe extern "C" fn(u64) -> i32> =
            unsafe { self.lib.get(b"cuCtxSynchronize") }?;

        let function = {
            let mut cache = self.modules.lock().unwrap();
            if let Some(&(_, f)) = cache.get(name) {
                f
            } else {
                let mut module = 0u64;
                let r = unsafe { load(&mut module, image.as_ptr() as *const c_void) };
                if r != 0 {
                    anyhow::bail!("cuModuleLoadData(cubin {}) failed with error {}", name, r);
                }
                let name_c = std::ffi::CString::new(name)?;
                let mut f = 0u64;
                let r = unsafe { get_fn(&mut f, module, name_c.as_ptr()) };
                if r != 0 {
                    anyhow::bail!("cuModuleGetFunction({}) failed with error {}", name, r);
                }
                cache.insert(name.to_string(), (module, f));
                f
            }
        };

        let r = unsafe {
            launch(
                function,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                std::ptr::null_mut(),
                params.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        if r != 0 {
            anyhow::bail!("cuLaunchKernel({}) failed with error {}", name, r);
        }
        if self.sync_each.load(Ordering::Relaxed) {
            let sync = unsafe { synchronize(self.ctx()) };
            if sync != 0 {
                anyhow::bail!("cuCtxSynchronize after {} failed with error {}", name, sync);
            }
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
        // Never trust the caller's len past the backing allocations.
        let len = len.min(input.len() / 4).min(output.len() / 4);
        if len == 0 {
            return Ok(());
        }
        let weight_elems = weight.len() / 4;
        // The row width is the weight length (as in rms_norm_rows); with no
        // weights the whole buffer is a single row with implicit weight 1.0.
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
        let params: [*const c_void; 8] = [
            &in_ptr as *const u64 as *const c_void,
            &weight_ptr as *const u64 as *const c_void,
            &out_ptr as *const u64 as *const c_void,
            &n as *const u32 as *const c_void,
            &weight_len as *const u32 as *const c_void,
            &rows_u as *const u32 as *const c_void,
            &total as *const u32 as *const c_void,
            &eps as *const f32 as *const c_void,
        ];
        const BLOCK: u32 = 256;
        let grid = ((rows_u + BLOCK - 1) / BLOCK).max(1);
        unsafe {
            self.launch_ptx_kernel(
                PTX_RMS_NORM,
                "rms_norm_f32",
                (grid, 1, 1),
                (BLOCK, 1, 1),
                &params,
            )
        }
    }

    unsafe fn try_rope_f32_device(
        &self,
        input: &DmaBuf,
        pos: usize,
        head_dim: usize,
        theta: f32,
    ) -> Result<()> {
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
        let params: [*const c_void; 5] = [
            &x_ptr as *const u64 as *const c_void,
            &hd as *const u32 as *const c_void,
            &p as *const u32 as *const c_void,
            &pairs_u as *const u32 as *const c_void,
            &theta as *const f32 as *const c_void,
        ];
        const BLOCK: u32 = 256;
        let grid = ((pairs_u + BLOCK - 1) / BLOCK).max(1);
        unsafe {
            self.launch_ptx_kernel(PTX_ROPE, "rope_f32", (grid, 1, 1), (BLOCK, 1, 1), &params)
        }
    }

    unsafe fn try_silu_mul_f32_device(
        &self,
        gate: &DmaBuf,
        up: &DmaBuf,
        output: &DmaBuf,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let gate_ptr = gate.as_ptr() as u64;
        let up_ptr = up.as_ptr() as u64;
        let out_ptr = output.as_ptr() as u64;
        let n = len as u32;
        let params: [*const c_void; 4] = [
            &gate_ptr as *const u64 as *const c_void,
            &up_ptr as *const u64 as *const c_void,
            &out_ptr as *const u64 as *const c_void,
            &n as *const u32 as *const c_void,
        ];
        const BLOCK: u32 = 256;
        let grid = ((n + BLOCK - 1) / BLOCK).max(1);
        unsafe {
            self.launch_ptx_kernel(
                PTX_SILU_MUL,
                "silu_mul_f32",
                (grid, 1, 1),
                (BLOCK, 1, 1),
                &params,
            )
        }
    }

    unsafe fn try_paged_attention_device(
        &self,
        q: &DmaBuf,
        k_blocks: &DmaBuf,
        v_blocks: &DmaBuf,
        block_table: &DmaBuf,
        out: &DmaBuf,
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        pos: usize,
    ) -> Result<()> {
        // Guard dimensions the PTX divides by or indexes with; otherwise bail
        // so the public method runs the host fallback (which returns an empty
        // result for the same invalid dimensions).
        anyhow::ensure!(
            tokens_per_block > 0 && kv_dim > 0 && head_dim > 0 && num_heads > 0 && num_kv_heads > 0,
            "invalid paged-attention dimensions"
        );
        anyhow::ensure!(
            kv_dim >= num_kv_heads * head_dim,
            "kv_dim too small for GQA heads"
        );

        let q_ptr = q.as_ptr() as u64;
        let k_ptr = k_blocks.as_ptr() as u64;
        let v_ptr = v_blocks.as_ptr() as u64;
        let table_ptr = block_table.as_ptr() as u64;
        let out_ptr = out.as_ptr() as u64;

        let tpb = tokens_per_block as u32;
        let kvd = kv_dim as u32;
        let hd = head_dim as u32;
        let nh = num_heads as u32;
        let nkh = num_kv_heads as u32;
        let p = pos as u32;
        let table_len = (block_table.len() / 4) as u32;
        let kv_len = (k_blocks.len().min(v_blocks.len()) / 4) as u32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let params: [*const c_void; 14] = [
            &q_ptr as *const u64 as *const c_void,
            &k_ptr as *const u64 as *const c_void,
            &v_ptr as *const u64 as *const c_void,
            &table_ptr as *const u64 as *const c_void,
            &out_ptr as *const u64 as *const c_void,
            &tpb as *const u32 as *const c_void,
            &kvd as *const u32 as *const c_void,
            &hd as *const u32 as *const c_void,
            &nh as *const u32 as *const c_void,
            &nkh as *const u32 as *const c_void,
            &p as *const u32 as *const c_void,
            &table_len as *const u32 as *const c_void,
            &kv_len as *const u32 as *const c_void,
            &scale as *const f32 as *const c_void,
        ];
        // One thread (a single-block CTA) per query head.
        unsafe {
            self.launch_ptx_kernel(
                PTX_PAGED_ATTENTION,
                "paged_attention_f32",
                (nh, 1, 1),
                (1, 1, 1),
                &params,
            )
        }
    }

    // ---- full GPU inference primitives ------------------------------------

    /// `y = W * x` where `W` holds f16 weights and `x`/`y` are f32 vectors.
    /// Errors are surfaced: callers decide whether to retry on the host.
    pub fn matvec_f16_f32(
        &self,
        weight: &DmaBuf,
        x: &DmaBuf,
        y: &DmaBuf,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        let w = weight.as_ptr() as u64;
        let xp = x.as_ptr() as u64;
        let yp = y.as_ptr() as u64;
        let r = rows as u32;
        let kk = k as u32;
        let params: [*const c_void; 5] = [
            &w as *const u64 as *const c_void,
            &xp as *const u64 as *const c_void,
            &yp as *const u64 as *const c_void,
            &r as *const u32 as *const c_void,
            &kk as *const u32 as *const c_void,
        ];
        // Four warps per block, one warp per output row.
        let grid = ((r + 3) / 4).max(1);
        unsafe {
            self.launch_ptx_kernel(
                PTX_MATVEC_F16_WARP,
                "matvec_f16_warp",
                (grid, 1, 1),
                (128, 1, 1),
                &params,
            )
        }
    }

    /// Qwen-style half-split RoPE over a concatenated `[heads, head_dim]` f32
    /// vector, entirely on the device.
    /// `y = W * x` with 4-bit packed weights (f16 block scale + 16 nibble
    /// bytes per 32 weights), dequantized in registers.
    pub fn matvec_q4_f32(
        &self,
        weight: &DmaBuf,
        x: &DmaBuf,
        y: &DmaBuf,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        anyhow::ensure!(k % 32 == 0, "4-bit matvec needs k divisible by 32");
        if rows == 0 || k == 0 {
            return Ok(());
        }
        let w = weight.as_ptr() as u64;
        let xp = x.as_ptr() as u64;
        let yp = y.as_ptr() as u64;
        let r = rows as u32;
        let kk = k as u32;
        let params: [*const c_void; 5] = [
            &w as *const u64 as *const c_void,
            &xp as *const u64 as *const c_void,
            &yp as *const u64 as *const c_void,
            &r as *const u32 as *const c_void,
            &kk as *const u32 as *const c_void,
        ];
        let grid = ((r + 255) / 256).max(1);
        unsafe {
            self.launch_cubin_kernel(
                Q4_GEMV_CUBIN,
                "matvec_q4_f32",
                (grid, 1, 1),
                (256, 1, 1),
                &params,
            )
        }
    }

    pub fn rope_half_split_f32(
        &self,
        x: &DmaBuf,
        pos: usize,
        head_dim: usize,
        heads: usize,
        theta: f32,
    ) -> Result<()> {
        if head_dim == 0 || head_dim % 2 != 0 || heads == 0 {
            return Ok(());
        }
        let xp = x.as_ptr() as u64;
        let hd = head_dim as u32;
        let p = pos as u32;
        let pairs = (heads * (head_dim / 2)) as u32;
        let params: [*const c_void; 5] = [
            &xp as *const u64 as *const c_void,
            &hd as *const u32 as *const c_void,
            &p as *const u32 as *const c_void,
            &pairs as *const u32 as *const c_void,
            &theta as *const f32 as *const c_void,
        ];
        const BLOCK: u32 = 128;
        let grid = ((pairs + BLOCK - 1) / BLOCK).max(1);
        unsafe {
            self.launch_ptx_kernel(
                PTX_ROPE_HALF_SPLIT,
                "rope_half_split_f32",
                (grid, 1, 1),
                (BLOCK, 1, 1),
                &params,
            )
        }
    }

    /// Elementwise device add: `out = a + b`.
    pub fn add_f32(&self, a: &DmaBuf, b: &DmaBuf, out: &DmaBuf, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let ap = a.as_ptr() as u64;
        let bp = b.as_ptr() as u64;
        let op = out.as_ptr() as u64;
        let len = n as u32;
        let params: [*const c_void; 4] = [
            &ap as *const u64 as *const c_void,
            &bp as *const u64 as *const c_void,
            &op as *const u64 as *const c_void,
            &len as *const u32 as *const c_void,
        ];
        const BLOCK: u32 = 256;
        let grid = ((len + BLOCK - 1) / BLOCK).max(1);
        unsafe {
            self.launch_ptx_kernel(PTX_ADD_F32, "add_f32", (grid, 1, 1), (BLOCK, 1, 1), &params)
        }
    }

    /// Host-to-device copy into a byte offset of an existing allocation.
    /// Used to append K/V rows to a persistent device KV cache.
    /// Device-to-device copy into a byte offset, without a host round-trip.
    pub fn copy_d2d_offset(
        &self,
        src: &DmaBuf,
        dst: &DmaBuf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            dst_offset.saturating_add(bytes) <= dst.len() && bytes <= src.len(),
            "D2D copy exceeds buffer bounds"
        );
        if bytes == 0 {
            return Ok(());
        }
        if src.is_shared() || dst.is_shared() {
            self.synchronize()?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst.as_ptr().add(dst_offset) as *mut u8,
                    bytes,
                );
            }
            return Ok(());
        }
        let memcpy: Symbol<unsafe extern "C" fn(u64, u64, usize) -> i32> =
            unsafe { self.lib.get(b"cuMemcpyDtoD_v2") }?;
        let r = unsafe {
            memcpy(
                dst.as_ptr() as u64 + dst_offset as u64,
                src.as_ptr() as u64,
                bytes,
            )
        };
        if r != 0 {
            anyhow::bail!("cuMemcpyDtoD failed with error {}", r);
        }
        Ok(())
    }

    pub fn copy_h2d_offset(&self, host: &[u8], device: &DmaBuf, offset: usize) -> Result<()> {
        if host.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(
            offset.saturating_add(host.len()) <= device.len(),
            "H2D offset exceeds buffer length"
        );
        if device.is_shared() {
            self.synchronize()?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    host.as_ptr(),
                    device.as_ptr().add(offset) as *mut u8,
                    host.len(),
                );
            }
            return Ok(());
        }
        let cu_memcpy_h2d: Symbol<unsafe extern "C" fn(u64, *const u8, usize, i32) -> i32> =
            unsafe { self.lib.get(b"cuMemcpyHtoD_v2") }?;
        let result = unsafe {
            cu_memcpy_h2d(
                device.as_ptr() as u64 + offset as u64,
                host.as_ptr(),
                host.len(),
                0,
            )
        };
        if result != 0 {
            anyhow::bail!("cuMemcpyHtoD at offset failed with error {}", result);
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

    fn host_paged_attention(
        &self,
        q: &DmaBuf,
        k_blocks: &DmaBuf,
        v_blocks: &DmaBuf,
        block_table: &DmaBuf,
        out: &DmaBuf,
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        pos: usize,
    ) -> Result<()> {
        let mut q_bytes = vec![0u8; q.len()];
        let mut k_bytes = vec![0u8; k_blocks.len()];
        let mut v_bytes = vec![0u8; v_blocks.len()];
        let mut table_bytes = vec![0u8; block_table.len()];
        self.copy_d2h(q, &mut q_bytes)?;
        self.copy_d2h(k_blocks, &mut k_bytes)?;
        self.copy_d2h(v_blocks, &mut v_bytes)?;
        self.copy_d2h(block_table, &mut table_bytes)?;

        let result = decode_paged_attention_host(
            &q_bytes,
            &k_bytes,
            &v_bytes,
            &table_bytes,
            tokens_per_block,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            pos,
        );
        let out_bytes = f32_to_bytes(&result);
        anyhow::ensure!(
            out_bytes.len() <= out.len(),
            "out buffer too small for paged-attention result ({} <= {})",
            out_bytes.len(),
            out.len()
        );
        self.copy_h2d(&out_bytes, out)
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

    /// GPU-resident paged-attention decode step (single query token per head).
    ///
    /// Attempts the embedded-PTX device kernel first. On any failure (missing
    /// driver, JIT/launch/sync error, invalid dimensions) it falls back to the
    /// host `novium_virt_kernels::paged_attention_decode` kernel via D2H/H2D
    /// copies, so the operation is never a silent no-op.
    ///
    /// - `block_table`: device `u32` physical block indices, one per logical
    ///   block.
    /// - Physical K/V layout:
    ///   `((block * tokens_per_block + t) * kv_dim + kv_head * head_dim + d)` f32,
    ///   where `kv_head = h / (num_heads / num_kv_heads)` (contiguous GQA groups).
    /// - One thread per head; online-softmax over `t in 0..=pos`, scale
    ///   `1/sqrt(head_dim)`, GQA `kv_head = h / kv_mul` (contiguous groups).
    /// - Result written to `out[h * head_dim + d]`.
    pub fn paged_attention_f32(
        &self,
        q: &DmaBuf,
        k_blocks: &DmaBuf,
        v_blocks: &DmaBuf,
        block_table: &DmaBuf,
        out: &DmaBuf,
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        pos: usize,
    ) -> Result<()> {
        match unsafe {
            self.try_paged_attention_device(
                q,
                k_blocks,
                v_blocks,
                block_table,
                out,
                tokens_per_block,
                kv_dim,
                head_dim,
                num_heads,
                num_kv_heads,
                pos,
            )
        } {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "CUDA paged_attention_f32 PTX kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_paged_attention(
                    q,
                    k_blocks,
                    v_blocks,
                    block_table,
                    out,
                    tokens_per_block,
                    kv_dim,
                    head_dim,
                    num_heads,
                    num_kv_heads,
                    pos,
                )
            }
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        let Ok(lib) = (unsafe { Library::new(cuda_lib_name()) }) else {
            return;
        };
        let unload = unsafe { lib.get::<unsafe extern "C" fn(u64) -> i32>(b"cuModuleUnload") };
        if let Ok(unload) = unload {
            for (_, (module, _)) in self.modules.lock().unwrap().drain() {
                let _ = unsafe { unload(module) };
            }
        }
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
        let mut ptr = 0u64;

        // Integrated GPUs have no dedicated VRAM: their buffers live in system
        // RAM. Prefer CUDA unified memory so host and device share one pointer.
        // `cuMemAllocManaged` is not exported by every driver version, and the
        // allocation itself may fail; either case falls back to cuMemAlloc_v2.
        if crate::dispatch::is_integrated(&self.device_name) {
            let managed: Result<Symbol<unsafe extern "C" fn(*mut u64, usize, u32) -> i32>, _> =
                unsafe { self.lib.get(b"cuMemAllocManaged") };
            if let Ok(cu_mem_alloc_managed) = managed {
                // CU_MEM_ATTACH_GLOBAL (1): visible to all devices in the
                // context, matching the behaviour of a normal device buffer.
                let result = unsafe { cu_mem_alloc_managed(&mut ptr, bytes, 1) };
                if result == 0 {
                    tracing::debug!(
                        device = %self.device_name,
                        "using CUDA unified memory for integrated device"
                    );
                    return Ok(DmaBuf::cuda_managed(ptr as *mut u8, bytes, self.device_id));
                }
                tracing::warn!(
                    device = %self.device_name,
                    error = result,
                    "cuMemAllocManaged failed; falling back to cuMemAlloc_v2"
                );
                ptr = 0;
            }
        }

        let cu_mem_alloc: Symbol<unsafe extern "C" fn(*mut u64, usize) -> i32> =
            unsafe { self.lib.get(b"cuMemAlloc_v2") }?;
        let result = unsafe { cu_mem_alloc(&mut ptr, bytes) };
        if result != 0 {
            anyhow::bail!("cuMemAlloc failed with error {}", result);
        }
        Ok(DmaBuf::new(ptr as *mut u8, bytes, self.device_id))
    }

    fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
        if device.is_shared() {
            // Unified memory is directly addressable by the host. A memcpy is
            // the correct way to fill it; the driver copy is unnecessary. Wait
            // for queued device work first so the write cannot race a kernel.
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
        let cu_memcpy_h2d: Symbol<unsafe extern "C" fn(u64, *const u8, usize, i32) -> i32> =
            unsafe { self.lib.get(b"cuMemcpyHtoD_v2") }?;
        let result = unsafe { cu_memcpy_h2d(device.as_ptr() as u64, host.as_ptr(), host.len(), 0) };
        if result != 0 {
            anyhow::bail!("cuMemcpyHtoD failed with error {}", result);
        }
        Ok(())
    }

    fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
        if device.is_shared() {
            // Mirror of copy_h2d: synchronise, then read the shared pointer
            // directly. The copy is a real read (not a no-op) so callers always
            // observe the latest device results.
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
        let cu_memcpy_d2h: Symbol<unsafe extern "C" fn(*mut u8, u64, usize, i32) -> i32> =
            unsafe { self.lib.get(b"cuMemcpyDtoH_v2") }?;
        let result =
            unsafe { cu_memcpy_d2h(host.as_mut_ptr(), device.as_ptr() as u64, host.len(), 0) };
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
                    "CUDA rms_norm_f32 PTX kernel unavailable/failed ({}); using host fallback",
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
                    "CUDA rope_f32 PTX kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_rope(input, pos, head_dim, theta)
            }
        }
    }

    fn rope_half_split_f32(
        &self,
        input: &DmaBuf,
        pos: usize,
        head_dim: usize,
        heads: usize,
        theta: f32,
    ) -> Result<()> {
        match CudaBackend::rope_half_split_f32(self, input, pos, head_dim, heads, theta) {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "CUDA half-split RoPE PTX kernel failed ({}); using host fallback",
                    e
                );
                ComputeBackend::rope_half_split_f32(self, input, pos, head_dim, heads, theta)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paged_attention_f32(
        &self,
        q: &DmaBuf,
        k_blocks: &DmaBuf,
        v_blocks: &DmaBuf,
        block_table: &DmaBuf,
        out: &DmaBuf,
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        pos: usize,
    ) -> Result<()> {
        CudaBackend::paged_attention_f32(
            self,
            q,
            k_blocks,
            v_blocks,
            block_table,
            out,
            tokens_per_block,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            pos,
        )
    }

    fn silu_mul_f32(&self, gate: &DmaBuf, up: &DmaBuf, output: &DmaBuf, len: usize) -> Result<()> {
        match unsafe { self.try_silu_mul_f32_device(gate, up, output, len) } {
            Ok(()) => Ok(()),
            Err(e) => {
                tracing::warn!(
                    "CUDA silu_mul_f32 PTX kernel unavailable/failed ({}); using host fallback",
                    e
                );
                self.host_silu_mul(gate, up, output, len)
            }
        }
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

/// Pure host-side argument packer for the paged-attention fallback.
///
/// Decodes little-endian f32 buffers and the little-endian u32 page table,
/// derives the `1/sqrt(head_dim)` scale, and calls the canonical kernel. Kept
/// separate from the D2H/H2D copies so it can be unit-tested without a GPU.
fn decode_paged_attention_host(
    q_bytes: &[u8],
    k_bytes: &[u8],
    v_bytes: &[u8],
    table_bytes: &[u8],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
) -> Vec<f32> {
    let q = bytes_to_f32(q_bytes);
    let k = bytes_to_f32(k_bytes);
    let v = bytes_to_f32(v_bytes);
    let table: Vec<usize> = table_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    novium_virt_kernels::paged_attention_decode(
        &q,
        &k,
        &v,
        &table,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
        pos,
        scale,
    )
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
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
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

    // Compile-only / no-GPU checks: the embedded PTX is well formed and the
    // byte helpers round-trip exactly. Fallback math is delegated to the
    // already-tested novium_virt_kernels::{rmsnorm_inplace, rope_inplace,
    // silu_mul_into} functions, so it matches the CPU semantics by construction.
    #[test]
    fn test_embedded_ptx_and_byte_helpers() {
        for ptx in [
            PTX_RMS_NORM,
            PTX_ROPE,
            PTX_SILU_MUL,
            PTX_PAGED_ATTENTION,
            PTX_MATVEC_F16,
            PTX_MATVEC_F16_WARP,
            PTX_ROPE_HALF_SPLIT,
            PTX_ADD_F32,
        ] {
            assert!(ptx.contains(".version 7.0"));
            assert!(ptx.contains(".target sm_50"));
            assert!(ptx.contains(".visible .entry"));
            assert!(ptx.contains("ret;"));
        }
        assert!(PTX_RMS_NORM.contains("rms_norm_f32"));
        assert!(PTX_ROPE.contains("rope_f32"));
        // Multi-head RoPE: frequency index wraps within each head while the
        // data index stays global (the first-head-only bug).
        assert!(PTX_ROPE.contains("rem.u32 %r15, %r8, %r1"));
        assert!(PTX_SILU_MUL.contains("silu_mul_f32"));
        assert!(PTX_PAGED_ATTENTION.contains("paged_attention_f32"));
        assert!(PTX_MATVEC_F16.contains("matvec_f16_f32"));
        assert!(PTX_MATVEC_F16.contains("cvt.f32.f16")); // f16 weights, f32 math
        assert!(PTX_ROPE_HALF_SPLIT.contains("rope_half_split_f32"));
        assert!(PTX_ADD_F32.contains("add_f32"));
        assert!(PTX_PAGED_ATTENTION.contains("ex2.approx.f32"));
        assert!(PTX_PAGED_ATTENTION.contains("ld.global.u32")); // page table reads

        let vals = [1.0f32, -2.5, 3.25, f32::NAN];
        let bytes = f32_to_bytes(&vals);
        let back = bytes_to_f32(&bytes);
        assert_eq!(back.len(), vals.len());
        for (a, b) in vals.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // Helper: encode a little-endian u32 page table into bytes, exactly the
    // representation `block_table` holds in device memory.
    fn table_bytes(entries: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(entries.len() * 4);
        for &e in entries {
            out.extend_from_slice(&e.to_le_bytes());
        }
        out
    }

    /// No-GPU check: the host fallback's byte unpacking + scale derivation feed
    /// the canonical kernel, and the synthetic page table actually redirects
    /// which physical blocks are attended (GQA head sharing included).
    #[test]
    fn test_paged_attention_fallback_matches_kernel_with_synthetic_page_table() {
        let tpb = 2usize;
        let head_dim = 4usize;
        let num_kv_heads = 1usize;
        let num_heads = 2usize; // GQA: both heads share kv head 0
        let kv_dim = num_kv_heads * head_dim;
        let pos = 3usize; // tokens 0..=3 -> logical blocks 0 and 1
        let nblocks = 3usize;

        let mut k = vec![0.0f32; nblocks * tpb * kv_dim];
        let mut v = vec![0.0f32; nblocks * tpb * kv_dim];
        for b in 0..nblocks {
            for t in 0..tpb {
                for d in 0..kv_dim {
                    let i = (b * tpb + t) * kv_dim + d;
                    k[i] = ((b * 7 + t * 3 + d) as f32) * 0.1;
                    v[i] = ((b * 2 + t * 5 + d) as f32) * 0.2 - 1.0;
                }
            }
        }
        let q: Vec<f32> = vec![0.1, -0.2, 0.3, 0.4, 0.5, 0.0, -0.1, 0.2];

        // Logical block 0 -> physical 2, logical block 1 -> physical 0.
        let table = [2u32, 0u32];
        let got = decode_paged_attention_host(
            &f32_to_bytes(&q),
            &f32_to_bytes(&k),
            &f32_to_bytes(&v),
            &table_bytes(&table),
            tpb,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            pos,
        );
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let expected = novium_virt_kernels::paged_attention_decode(
            &q,
            &k,
            &v,
            &[2usize, 0usize],
            tpb,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            pos,
            scale,
        );
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() <= 1e-5, "fallback {} != kernel {}", a, b);
        }

        // The remapped table must change the result vs. an identity table;
        // otherwise the test would not really exercise paging.
        let identity = novium_virt_kernels::paged_attention_decode(
            &q,
            &k,
            &v,
            &[0usize, 1usize],
            tpb,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            pos,
            scale,
        );
        assert!(
            got.iter()
                .zip(identity.iter())
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "synthetic page table did not affect the result"
        );
    }

    /// No-GPU check: zero queries give uniform scores, so the output is the
    /// plain mean of the V rows selected through the (reordered) page table.
    #[test]
    fn test_paged_attention_fallback_uniform_scores_known_mean() {
        let tpb = 2usize;
        let head_dim = 2usize;
        let num_kv_heads = 1usize;
        let num_heads = 1usize;
        let kv_dim = head_dim * num_kv_heads;
        let pos = 3usize;
        let nblocks = 2usize;

        // Physical block 0 rows: (1,2), (3,4). Physical block 1: (10,20), (30,40).
        let k = vec![0.0f32; nblocks * tpb * kv_dim];
        let v: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let q = vec![0.0f32; num_heads * head_dim];

        // Logical 0 -> physical 1, logical 1 -> physical 0.
        let got = decode_paged_attention_host(
            &f32_to_bytes(&q),
            &f32_to_bytes(&k),
            &f32_to_bytes(&v),
            &table_bytes(&[1u32, 0u32]),
            tpb,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            pos,
        );
        // Attended V rows: (10,20), (30,40), (1,2), (3,4) -> mean (11, 16.5).
        assert_eq!(got.len(), head_dim);
        assert!((got[0] - 11.0).abs() <= 1e-5, "got {}", got[0]);
        assert!((got[1] - 16.5).abs() <= 1e-5, "got {}", got[1]);
    }
}
