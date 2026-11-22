//! Quantized low-bit matrix multiplication kernels.
//! Runtime-dispatched SIMD implementations for x86 AVX-512, ARM Neon, RISC-V Vector.
//! Supports INT4, FP4, MXFP4/6/8, NVFP4, Q8/16, IQ2-4 GEMM with dequantize-and-accumulate inner loops.
//!
//! Memory layout:
//!   A: row-major, m rows × k_packed bytes (k_packed = k/2 for INT4)
//!   B: row-major, k rows × n_packed bytes (n_packed = ceil(n/2) for INT4)
//!   C: row-major, m rows × n columns (f32)

use serde::{Deserialize, Serialize};

pub mod gemm_deep;
pub mod parallel;
pub mod sparse;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantFormat {
    Int4,
    Fp4,
    Mxfp4,
    Mxfp6,
    Mxfp8,
    Nvfp4,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuFeature {
    Scalar,
    Avx2,
    Avx512,
    Neon,
    Rvv,
}

#[derive(Debug)]
pub struct GemmParams {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub format: QuantFormat,
    pub scale: f32,
}

impl GemmParams {
    pub fn new(m: usize, n: usize, k: usize, format: QuantFormat) -> Self {
        Self {
            m,
            n,
            k,
            format,
            scale: 1.0,
        }
    }
}

pub fn detect_features() -> CpuFeature {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return CpuFeature::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return CpuFeature::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return CpuFeature::Neon;
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        return CpuFeature::Rvv;
    }
    CpuFeature::Scalar
}

pub fn dequant_int4(packed: u8, scale: f32) -> (f32, f32) {
    let lo = (packed & 0x0F) as i8;
    let hi = (packed >> 4) as i8;
    let lo = if lo > 7 { lo - 16 } else { lo };
    let hi = if hi > 7 { hi - 16 } else { hi };
    (lo as f32 * scale, hi as f32 * scale)
}

pub fn dequant_fp4(val: u8, scale: f32) -> f32 {
    let sign = if val & 0x08 != 0 { -1.0 } else { 1.0 };
    let exp = (val >> 1) & 0x03;
    let mantissa = val & 0x01;
    let magnitude = match exp {
        0 => 0.5 * mantissa as f32,
        1 => 1.0 + 0.5 * mantissa as f32,
        2 => 2.0 + mantissa as f32,
        3 => 4.0 + 2.0 * mantissa as f32,
        _ => 0.0,
    };
    sign * magnitude * scale
}

pub fn dequant_mxfp6(val: u8, block_scale: f32) -> f32 {
    let sign = if val & 0x20 != 0 { -1.0 } else { 1.0 };
    let exp = (val >> 3) & 0x03;
    let mantissa = val & 0x07;
    let magnitude = match exp {
        0 => mantissa as f32 / 8.0,
        1 => 1.0 + mantissa as f32 / 8.0,
        2 => 2.0 + mantissa as f32 / 4.0,
        3 => 4.0 + mantissa as f32 / 2.0,
        _ => 0.0,
    };
    sign * magnitude * block_scale
}

pub fn dequant_mxfp4(val: u8, block_scale: f32) -> f32 {
    let sign = if val & 0x08 != 0 { -1.0 } else { 1.0 };
    let exp = (val >> 1) & 0x03;
    let mantissa = val & 0x01;
    let magnitude = match exp {
        0 => 0.5 * mantissa as f32,
        1 => 1.0 + 0.5 * mantissa as f32,
        2 => 2.0 + mantissa as f32,
        3 => 4.0 + 2.0 * mantissa as f32,
        _ => 0.0,
    };
    sign * magnitude * block_scale
}

pub fn dequant_mxfp8(val: u8, block_scale: f32) -> f32 {
    let sign = if val & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (val >> 3) & 0x0F;
    let mantissa = val & 0x07;
    let magnitude = if exp == 0 {
        mantissa as f32 / 8.0
    } else {
        let e = exp as i32 - 7;
        (1.0 + mantissa as f32 / 8.0) * (2.0f32).powi(e)
    };
    sign * magnitude * block_scale
}

pub fn dequant_nvfp4(val: u8, block_scale: f32) -> f32 {
    let sign = if val & 0x08 != 0 { -1.0 } else { 1.0 };
    let exp = (val >> 1) & 0x03;
    let mantissa = val & 0x01;
    let magnitude = match exp {
        0 => 0.5 * mantissa as f32,
        1 => 1.0 + 0.5 * mantissa as f32,
        2 => 2.0 + mantissa as f32,
        3 => 4.0 + 2.0 * mantissa as f32,
        _ => 0.0,
    };
    sign * magnitude * block_scale
}

pub fn dequant_q8_0(val: u8, scale: f32) -> f32 {
    (val as i8) as f32 * scale
}

pub fn dequant_q8_1(hi: u8, lo: u8, scale: f32) -> (f32, f32) {
    ((hi as i8) as f32 * scale, (lo as i8) as f32 * scale)
}

pub fn dequant_q2k(val: u8, scale: f32) -> [f32; 4] {
    let bits = [
        val & 0x03,
        (val >> 2) & 0x03,
        (val >> 4) & 0x03,
        (val >> 6) & 0x03,
    ];
    bits.map(|b| (b as i8 - 2) as f32 * scale)
}

pub fn dequant_q3k(val: u8, scale: f32) -> [f32; 4] {
    let bits = [
        val & 0x03,
        (val >> 2) & 0x03,
        (val >> 4) & 0x03,
        (val >> 6) & 0x03,
    ];
    bits.map(|b| (b as i8 - 1) as f32 * scale)
}

pub fn dequant_q4k(val: u8, scale: f32) -> [f32; 4] {
    let bits = [val & 0x07, (val >> 3) & 0x07, (val >> 6) & 0x01];
    [
        bits[0] as f32 * scale,
        bits[1] as f32 * scale,
        bits[2] as f32 * scale,
        0.0,
    ]
}

pub fn dequant_q5k(val: u8, scale: f32) -> [f32; 4] {
    let bits = [val & 0x0F, (val >> 4) & 0x0F];
    [
        (bits[0] as i8 - 8) as f32 * scale,
        (bits[1] as i8 - 8) as f32 * scale,
        0.0,
        0.0,
    ]
}

pub fn dequant_q6k(val: u8, scale: f32) -> [f32; 4] {
    let bits = [val & 0x3F];
    [(bits[0] as i8 - 32) as f32 * scale, 0.0, 0.0, 0.0]
}

pub fn dequant_iq2_xxs(val: u8, scale: f32) -> [f32; 4] {
    let bits = [
        val & 0x03,
        (val >> 2) & 0x03,
        (val >> 4) & 0x03,
        (val >> 6) & 0x03,
    ];
    bits.map(|b| (b as i8) as f32 * scale)
}

pub fn dequant_iq2_xs(val: u8, scale: f32) -> [f32; 4] {
    let bits = [
        val & 0x03,
        (val >> 2) & 0x03,
        (val >> 4) & 0x03,
        (val >> 6) & 0x03,
    ];
    bits.map(|b| (b as i8 - 1) as f32 * scale)
}

pub fn dequant_iq3_xxs(val: u8, scale: f32) -> [f32; 4] {
    let bits = [val & 0x07, (val >> 3) & 0x07];
    [
        (bits[0] as i8 - 4) as f32 * scale,
        (bits[1] as i8 - 4) as f32 * scale,
        0.0,
        0.0,
    ]
}

pub fn dequant_iq1s(val: u8, scale: f32) -> f32 {
    (val as i8) as f32 * scale
}

pub fn dequant_iq4_nl(val: u8, scale: f32) -> f32 {
    let nib = (val & 0x0F) as i8;
    let nib = if nib > 7 { nib - 16 } else { nib };
    nib as f32 * scale
}

pub fn dequant_iq3s(val: u8, scale: f32) -> [f32; 4] {
    let bits = [val & 0x07, (val >> 3) & 0x07];
    [
        (bits[0] as i8 - 4) as f32 * scale,
        (bits[1] as i8 - 4) as f32 * scale,
        0.0,
        0.0,
    ]
}

pub fn dequant_iq2s(val: u8, scale: f32) -> [f32; 4] {
    let bits = [
        val & 0x03,
        (val >> 2) & 0x03,
        (val >> 4) & 0x03,
        (val >> 6) & 0x03,
    ];
    bits.map(|b| (b as i8) as f32 * scale)
}

pub fn dequant_iq4xs(val: u8, scale: f32) -> f32 {
    let nib = (val & 0x0F) as i8;
    let nib = if nib > 7 { nib - 16 } else { nib };
    nib as f32 * scale
}

/// Dequantize one B element for column `j`.
/// A is always packed INT4 activations; B packing depends on `format`.
/// Sub-byte formats select the right nibble / 2-bit group via `j`.
#[inline]
pub fn dequant_b_byte(format: QuantFormat, b_byte: u8, j: usize, scale: f32) -> f32 {
    match format {
        QuantFormat::Int4 => {
            if j % 2 == 0 {
                dequant_int4(b_byte, scale).0
            } else {
                dequant_int4(b_byte, scale).1
            }
        }
        QuantFormat::Fp4 => dequant_fp4(b_byte & 0x0F, scale),
        QuantFormat::Mxfp6 => dequant_mxfp6(b_byte & 0x3F, scale),
        QuantFormat::Mxfp4 => dequant_mxfp4(b_byte & 0x0F, scale),
        QuantFormat::Mxfp8 => dequant_mxfp8(b_byte, scale),
        QuantFormat::Nvfp4 => dequant_nvfp4(b_byte & 0x0F, scale),
        QuantFormat::Q8_0 | QuantFormat::Q8_1 => dequant_q8_0(b_byte, scale),
        QuantFormat::Q2K => dequant_q2k(b_byte, scale)[j % 4],
        QuantFormat::Q3K => dequant_q3k(b_byte, scale)[j % 4],
        QuantFormat::Q4K => dequant_q4k(b_byte, scale)[(j % 4).min(2)],
        QuantFormat::Q5K => dequant_q5k(b_byte, scale)[(j % 4).min(1)],
        QuantFormat::Q6K => dequant_q6k(b_byte, scale)[0],
        QuantFormat::Iq2Xxs => dequant_iq2_xxs(b_byte, scale)[j % 4],
        QuantFormat::Iq2Xs => dequant_iq2_xs(b_byte, scale)[j % 4],
        QuantFormat::Iq3Xxs => dequant_iq3_xxs(b_byte, scale)[(j % 4).min(1)],
        QuantFormat::Iq1S => dequant_iq1s(b_byte, scale),
        QuantFormat::Iq4Nl => dequant_iq4_nl(b_byte & 0x0F, scale),
        QuantFormat::Iq3S => dequant_iq3s(b_byte, scale)[(j % 4).min(1)],
        QuantFormat::Iq2S => dequant_iq2s(b_byte, scale)[j % 4],
        QuantFormat::Iq4Xs => dequant_iq4xs(b_byte & 0x0F, scale),
    }
}

/// Scalar GEMM: C[m,n] = A[m,k] * B[k,n] with dequantization.
/// A is packed INT4 along k (k_packed = ceil(k/2) bytes per row).
/// B packing along n depends on format; see `dequant_b_byte`.
pub fn gemm_scalar(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    let k_packed = (params.k + 1) / 2;
    let (n_packed, packed_cols) = match params.format {
        QuantFormat::Int4
        | QuantFormat::Fp4
        | QuantFormat::Mxfp4
        | QuantFormat::Nvfp4
        | QuantFormat::Iq4Nl
        | QuantFormat::Iq4Xs => ((params.n + 1) / 2, 2),
        QuantFormat::Q8_0 | QuantFormat::Q8_1 | QuantFormat::Iq1S | QuantFormat::Mxfp8 => {
            (params.n, 1)
        }
        QuantFormat::Q2K
        | QuantFormat::Q3K
        | QuantFormat::Iq2Xxs
        | QuantFormat::Iq2Xs
        | QuantFormat::Iq2S => ((params.n + 3) / 4, 4),
        _ => ((params.n + 1) / 2, 2),
    };
    for i in 0..params.m {
        for j in 0..params.n {
            let mut acc = 0.0f32;
            for kk in 0..params.k {
                let a_byte = a[i * k_packed + kk / 2];
                let a_val = if kk % 2 == 0 {
                    dequant_int4(a_byte, params.scale).0
                } else {
                    dequant_int4(a_byte, params.scale).1
                };
                let b_byte = b[kk * n_packed + j / packed_cols];
                acc += a_val * dequant_b_byte(params.format, b_byte, j, params.scale);
            }
            c[i * params.n + j] = acc;
        }
    }
}

/// Exact integer dot product of two i16 vectors into i32. Integer addition is
/// associative, so the result is bit-identical regardless of reduction order —
/// the foundation for batch-invariant matvecs (no single-thread fallback).
#[inline]
pub fn dot_i16(x: &[i16], y: &[i16]) -> i32 {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    {
        // AVX-512 VNNI: dpwssd accumulates 32 signed i16 pairs per instruction
        // into 16 i32 lanes — 2× the width of the AVX2 madd path.
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vnni")
            && x.len() >= 32
        {
            return unsafe { dot_i16_avx512(x, y) };
        }
        if is_x86_feature_detected!("avx2") && x.len() >= 16 {
            return unsafe { dot_i16_avx2(x, y) };
        }
    }
    x.iter().zip(y).map(|(&a, &b)| a as i32 * b as i32).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dot_i16_avx512(x: &[i16], y: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    let n = x.len().min(y.len());
    let mut acc = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 32 <= n {
        let vx = _mm512_loadu_si512(x.as_ptr().add(i) as *const __m512i);
        let vy = _mm512_loadu_si512(y.as_ptr().add(i) as *const __m512i);
        acc = _mm512_dpwssd_epi32(acc, vx, vy);
        i += 32;
    }
    let mut buf = [0i32; 16];
    _mm512_storeu_si512(buf.as_mut_ptr() as *mut __m512i, acc);
    let mut total: i32 = buf.iter().sum();
    while i < n {
        total += x[i] as i32 * y[i] as i32;
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i16_avx2(x: &[i16], y: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    let n = x.len().min(y.len());
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= n {
        let vx = _mm256_loadu_si256(x.as_ptr().add(i) as *const __m256i);
        let vy = _mm256_loadu_si256(y.as_ptr().add(i) as *const __m256i);
        // 16-bit pairs -> four 32-bit products, accumulated exactly.
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(vx, vy));
        i += 16;
    }
    let mut buf = [0i32; 8];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
    let mut total: i32 = buf.iter().sum();
    while i < n {
        total += x[i] as i32 * y[i] as i32;
        i += 1;
    }
    total
}

/// Quantize f32 activations to signed i16 with a fixed scale (saturating).
/// `scale` maps integer back to f32: `value ≈ quantized as f32 * scale`.
pub fn quantize_i16(values: &[f32], scale: f32) -> Vec<i16> {
    if !scale.is_finite() || scale <= 0.0 {
        return vec![0; values.len()];
    }
    values
        .iter()
        .map(|&v| (v / scale).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16)
        .collect()
}

/// Exact integer matvec: each output row is an associative i16×i16→i32 dot.
/// Because integer addition is associative, row-sharding across threads yields
/// bit-identical results — the basis for fast batch-invariant inference.
pub fn matvec_i16(x: &[i16], w: &[i16], in_dim: usize, out_dim: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(out_dim);
    for i in 0..out_dim {
        let start = i * in_dim;
        let end = start + in_dim;
        if end > w.len() {
            out.resize(out_dim, 0);
            return out;
        }
        out.push(dot_i16(x, &w[start..end]));
    }
    out
}

/// Row-sharded exact integer matvec using the async priority scheduler.
pub fn matvec_i16_parallel(
    x: &[i16],
    w: &[i16],
    in_dim: usize,
    out_dim: usize,
    threads: usize,
    priority: i32,
) -> Vec<i32> {
    if threads <= 1 || out_dim < 64 {
        return matvec_i16(x, w, in_dim, out_dim);
    }
    let mut out = vec![0i32; out_dim];
    let chunk = (out_dim + threads - 1) / threads;
    let out_ptr = out.as_mut_ptr();
    let w_ptr = w.as_ptr();
    let x_ptr = x.as_ptr();
    let mut jobs = Vec::with_capacity(threads);
    for t in 0..threads {
        let start = t * chunk;
        let end = (start + chunk).min(out_dim);
        if start >= end {
            break;
        }
        let rows = end - start;
        let out_p = crate::parallel::SendPtr::new(unsafe { out_ptr.add(start) });
        let w_p = crate::parallel::SendConstPtr::new(unsafe { w_ptr.add(start * in_dim) });
        let x_p = crate::parallel::SendConstPtr::new(x_ptr);
        jobs.push(move || {
            let dst = unsafe { std::slice::from_raw_parts_mut(out_p.get(), rows) };
            let src = unsafe { std::slice::from_raw_parts(w_p.get(), rows * in_dim) };
            let xv = unsafe { std::slice::from_raw_parts(x_p.get(), in_dim) };
            let values = matvec_i16(xv, src, in_dim, rows);
            dst.copy_from_slice(&values);
        });
    }
    crate::parallel::parallel_run(threads, priority, jobs);
    out
}

/// SIMD f32 dot product used by attention and same-network fast paths.
#[inline]
pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && x.len() >= 8 {
            return unsafe { dot_f32_avx2(x, y) };
        }
    }
    let mut acc = 0.0f32;
    for i in 0..x.len() {
        acc += x[i] * y[i];
    }
    acc
}

/// Dequantize one ternary weight (`-1`, `0` or `+1`) as `scale * value`.
#[inline]
pub fn dequant_ternary(value: i8, scale: f32) -> f32 {
    (value as f32) * scale
}

/// Dot product of one ternary weight row with a f32 input vector.
///
/// `weights_ternary` stores one byte per weight (`-1`/`0`/`+1`). `scales`
/// follows the GGUF-style dequant rule `dequant = scale * value`:
/// * `scales.len() == 1`: a single scale for the whole row. Zeros are skipped
///   and the accumulated input values are scaled once at the end.
/// * `scales.len() >= weights.len()`: one scale per weight. The row is
///   dequantized into a scratch buffer and the SIMD [`dot_f32`] kernel is used.
/// * empty `scales`: unit scale.
pub fn ternary_dot(weights_ternary: &[i8], scales: &[f32], input: &[f32]) -> f32 {
    let n = weights_ternary.len().min(input.len());
    if n == 0 {
        return 0.0;
    }
    if scales.len() == 1 {
        let scale = scales[0];
        let mut acc = 0.0f32;
        for k in 0..n {
            let value = weights_ternary[k];
            if value != 0 {
                acc += (value as f32) * input[k];
            }
        }
        return acc * scale;
    }
    let mut deq = Vec::with_capacity(n);
    for k in 0..n {
        let scale = scales.get(k).copied().unwrap_or(1.0);
        deq.push(dequant_ternary(weights_ternary[k], scale));
    }
    dot_f32(&deq, &input[..n])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(x: &[f32], y: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    // Eight independent accumulators hide the 4-cycle FMA latency and keep
    // the AVX2 FMA pipes busy on long (1024-wide) prefill dots.
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut i = 0;
    while i + 64 <= x.len() {
        for a in acc.iter_mut() {
            *a = _mm256_fmadd_ps(
                _mm256_loadu_ps(x.as_ptr().add(i)),
                _mm256_loadu_ps(y.as_ptr().add(i)),
                *a,
            );
            i += 8;
        }
    }
    while i + 8 <= x.len() {
        acc[0] = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i)),
            _mm256_loadu_ps(y.as_ptr().add(i)),
            acc[0],
        );
        i += 8;
    }
    acc[0] = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    acc[4] = _mm256_add_ps(_mm256_add_ps(acc[4], acc[5]), _mm256_add_ps(acc[6], acc[7]));
    acc[0] = _mm256_add_ps(acc[0], acc[4]);
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc[0]);
    let mut total: f32 = buf.iter().sum();
    while i < x.len() {
        total += x[i] * y[i];
        i += 1;
    }
    total
}

/// Eight dot products sharing one input row — one A load feeds eight FMA lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot8_f32_avx(a: &[f32], b: [&[f32]; 8]) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let n = a.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        for d in 0..8 {
            acc[d] = _mm256_fmadd_ps(va, _mm256_loadu_ps(b[d].as_ptr().add(i)), acc[d]);
        }
        i += 8;
    }
    let mut out = [0.0f32; 8];
    for d in 0..8 {
        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc[d]);
        out[d] = buf.iter().sum();
    }
    while i < n {
        let va = a[i];
        for d in 0..8 {
            out[d] += va * b[d][i];
        }
        i += 1;
    }
    out
}

/// Four dot products sharing one input row — one A load feeds four FMA lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_f32_avx(a: &[f32], b0: &[f32], b1: &[f32], b2: &[f32], b3: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let n = a.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        acc[0] = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0.as_ptr().add(i)), acc[0]);
        acc[1] = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1.as_ptr().add(i)), acc[1]);
        acc[2] = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2.as_ptr().add(i)), acc[2]);
        acc[3] = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3.as_ptr().add(i)), acc[3]);
        i += 8;
    }
    let mut out = [0.0f32; 4];
    for d in 0..4 {
        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc[d]);
        out[d] = buf.iter().sum();
    }
    while i < n {
        let va = a[i];
        out[0] += va * b0[i];
        out[1] += va * b1[i];
        out[2] += va * b2[i];
        out[3] += va * b3[i];
        i += 1;
    }
    out
}

pub fn gemm(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    let features = detect_features();
    match features {
        CpuFeature::Avx512 => gemm_avx512(a, b, c, params),
        CpuFeature::Avx2 => gemm_avx2(a, b, c, params),
        CpuFeature::Neon => gemm_neon(a, b, c, params),
        CpuFeature::Rvv => gemm_rvv(a, b, c, params),
        CpuFeature::Scalar => gemm_scalar(a, b, c, params),
    }
}

#[cfg(target_arch = "x86_64")]
pub fn gemm_avx512(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    let k_packed = (params.k + 1) / 2;
    if k_packed < 16 {
        gemm_scalar(a, b, c, params);
        return;
    }
    use std::arch::x86_64::*;
    unsafe {
        let scale_vec = _mm512_set1_ps(params.scale);
        let (n_packed, packed_cols) = match params.format {
            QuantFormat::Q8_0 | QuantFormat::Q8_1 | QuantFormat::Iq1S | QuantFormat::Mxfp8 => {
                (params.n, 1)
            }
            QuantFormat::Q2K
            | QuantFormat::Q3K
            | QuantFormat::Iq2Xxs
            | QuantFormat::Iq2Xs
            | QuantFormat::Iq2S => ((params.n + 3) / 4, 4),
            _ => ((params.n + 1) / 2, 2),
        };
        for i in 0..params.m {
            for j in 0..params.n {
                let mut total = 0.0f32;
                for kk in (0..params.k).step_by(32) {
                    let a_ptr = a.as_ptr().add(i * k_packed + kk / 2);
                    let a_bytes = _mm_loadu_si128(a_ptr as *const _);
                    let a_ext = _mm512_cvtepu8_epi32(a_bytes);
                    let a_lo = _mm512_srai_epi32(_mm512_slli_epi32(a_ext, 28), 28);
                    let a_hi = _mm512_srai_epi32(
                        _mm512_slli_epi32(
                            _mm512_and_si512(_mm512_srli_epi32(a_ext, 4), _mm512_set1_epi32(0x0F)),
                            28,
                        ),
                        28,
                    );
                    let a_lo_f = _mm512_mul_ps(_mm512_cvtepi32_ps(a_lo), scale_vec);
                    let a_hi_f = _mm512_mul_ps(_mm512_cvtepi32_ps(a_hi), scale_vec);
                    let mut a_lo_arr = [0.0f32; 16];
                    let mut a_hi_arr = [0.0f32; 16];
                    _mm512_storeu_ps(a_lo_arr.as_mut_ptr(), a_lo_f);
                    _mm512_storeu_ps(a_hi_arr.as_mut_ptr(), a_hi_f);
                    for lane in 0..16 {
                        let k_lo = kk + lane * 2;
                        let k_hi = k_lo + 1;
                        if k_lo >= params.k {
                            break;
                        }
                        let b_byte_lo = b[k_lo * n_packed + j / packed_cols];
                        total += a_lo_arr[lane]
                            * dequant_b_byte(params.format, b_byte_lo, j, params.scale);
                        if k_hi < params.k {
                            let b_byte_hi = b[k_hi * n_packed + j / packed_cols];
                            total += a_hi_arr[lane]
                                * dequant_b_byte(params.format, b_byte_hi, j, params.scale);
                        }
                    }
                }
                c[i * params.n + j] = total;
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn gemm_avx512(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    gemm_scalar(a, b, c, params)
}

#[cfg(target_arch = "x86_64")]
pub fn gemm_avx2(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    let k_packed = (params.k + 1) / 2;
    if k_packed < 8 {
        gemm_scalar(a, b, c, params);
        return;
    }
    use std::arch::x86_64::*;
    unsafe {
        let scale_vec = _mm256_set1_ps(params.scale);
        let (n_packed, packed_cols) = match params.format {
            QuantFormat::Q8_0 | QuantFormat::Q8_1 | QuantFormat::Iq1S | QuantFormat::Mxfp8 => {
                (params.n, 1)
            }
            QuantFormat::Q2K
            | QuantFormat::Q3K
            | QuantFormat::Iq2Xxs
            | QuantFormat::Iq2Xs
            | QuantFormat::Iq2S => ((params.n + 3) / 4, 4),
            _ => ((params.n + 1) / 2, 2),
        };
        for i in 0..params.m {
            for j in 0..params.n {
                let mut total = 0.0f32;
                for kk in (0..params.k).step_by(16) {
                    let a_ptr = a.as_ptr().add(i * k_packed + kk / 2);
                    let a_bytes = _mm_loadl_epi64(a_ptr as *const _);
                    let a_ext = _mm256_cvtepu8_epi32(a_bytes);
                    let a_lo = _mm256_srai_epi32(_mm256_slli_epi32(a_ext, 28), 28);
                    let a_hi = _mm256_srai_epi32(
                        _mm256_slli_epi32(
                            _mm256_and_si256(_mm256_srli_epi32(a_ext, 4), _mm256_set1_epi32(0x0F)),
                            28,
                        ),
                        28,
                    );
                    let a_lo_f = _mm256_mul_ps(_mm256_cvtepi32_ps(a_lo), scale_vec);
                    let a_hi_f = _mm256_mul_ps(_mm256_cvtepi32_ps(a_hi), scale_vec);
                    let mut a_lo_arr = [0.0f32; 8];
                    let mut a_hi_arr = [0.0f32; 8];
                    _mm256_storeu_ps(a_lo_arr.as_mut_ptr(), a_lo_f);
                    _mm256_storeu_ps(a_hi_arr.as_mut_ptr(), a_hi_f);
                    for lane in 0..8 {
                        let k_lo = kk + lane * 2;
                        let k_hi = k_lo + 1;
                        if k_lo >= params.k {
                            break;
                        }
                        let b_byte_lo = b[k_lo * n_packed + j / packed_cols];
                        total += a_lo_arr[lane]
                            * dequant_b_byte(params.format, b_byte_lo, j, params.scale);
                        if k_hi < params.k {
                            let b_byte_hi = b[k_hi * n_packed + j / packed_cols];
                            total += a_hi_arr[lane]
                                * dequant_b_byte(params.format, b_byte_hi, j, params.scale);
                        }
                    }
                }
                c[i * params.n + j] = total;
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn gemm_avx2(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    gemm_scalar(a, b, c, params)
}

#[cfg(target_arch = "aarch64")]
pub fn gemm_neon(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    gemm_scalar(a, b, c, params)
}

#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_neon(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    gemm_scalar(a, b, c, params)
}

#[cfg(target_arch = "riscv64")]
pub fn gemm_rvv(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    gemm_scalar(a, b, c, params)
}

#[cfg(not(target_arch = "riscv64"))]
pub fn gemm_rvv(a: &[u8], b: &[u8], c: &mut [f32], params: &GemmParams) {
    gemm_scalar(a, b, c, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dequant_int4() {
        let (lo, hi) = dequant_int4(0x17, 1.0);
        assert_eq!(lo, 7.0);
        assert_eq!(hi, 1.0);
        let (lo, hi) = dequant_int4(0x8F, 0.5);
        assert_eq!(lo, -1.0 * 0.5);
        assert_eq!(hi, -8.0 * 0.5);
    }

    #[test]
    fn test_dequant_fp4() {
        assert_eq!(dequant_fp4(0x00, 1.0), 0.0);
        assert!((dequant_fp4(0x01, 1.0) - 0.5).abs() < 1e-6);
        assert!((dequant_fp4(0x02, 1.0) - 1.0).abs() < 1e-6);
        assert!((dequant_fp4(0x03, 1.0) - 1.5).abs() < 1e-6);
        assert!((dequant_fp4(0x08, 1.0) + 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_dequant_mxfp6() {
        assert!((dequant_mxfp6(0x00, 1.0) - 0.0).abs() < 1e-6);
        assert!((dequant_mxfp6(0x08, 1.0) - 1.0).abs() < 1e-6);
        assert!((dequant_mxfp6(0x10, 1.0) - 2.0).abs() < 1e-6);
        assert!((dequant_mxfp6(0x20, 1.0) + 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_gemm_scalar_basic() {
        let a = vec![0x11u8, 0x22u8];
        let b = vec![0x11u8, 0x33u8, 0x11u8, 0x33u8];
        let mut c = vec![0.0f32; 4];
        let params = GemmParams::new(2, 2, 2, QuantFormat::Int4);
        gemm_scalar(&a, &b, &mut c, &params);
        assert!(c[0] > 0.0);
    }

    #[test]
    fn test_gemm_dispatch_matches_scalar() {
        let m = 4;
        let n = 8;
        let k = 16;
        let k_packed = (k + 1) / 2;
        let n_packed = (n + 1) / 2;
        let a: Vec<u8> = (0..m * k_packed).map(|i| (i % 256) as u8).collect();
        let b: Vec<u8> = (0..k * n_packed).map(|i| ((i * 3) % 256) as u8).collect();
        let params = GemmParams::new(m, n, k, QuantFormat::Int4);
        let mut c_scalar = vec![0.0f32; m * n];
        let mut c_simd = vec![0.0f32; m * n];
        gemm_scalar(&a, &b, &mut c_scalar, &params);
        gemm(&a, &b, &mut c_simd, &params);
        for i in 0..m * n {
            assert!(
                (c_scalar[i] - c_simd[i]).abs() < 1e-3,
                "mismatch at {}: scalar={}, simd={}",
                i,
                c_scalar[i],
                c_simd[i]
            );
        }
    }

    #[test]
    fn test_detect_features() {
        let features = detect_features();
        assert!(!matches!(features, CpuFeature::Scalar) || cfg!(target_arch = "x86_64"));
    }

    #[test]
    fn test_nvfp4_dequant() {
        assert!((dequant_nvfp4(0x00, 1.0) - 0.0).abs() < 1e-6);
        assert!(dequant_nvfp4(0x02, 1.0) > 0.5);
    }

    #[test]
    fn test_mxfp4_dequant() {
        assert!((dequant_mxfp4(0x00, 1.0) - 0.0).abs() < 1e-6);
        assert!(dequant_mxfp4(0x02, 1.0) > 0.5);
    }

    #[test]
    fn test_mxfp8_dequant() {
        assert!((dequant_mxfp8(0x00, 1.0) - 0.0).abs() < 1e-6);
        assert!((dequant_mxfp8(0x01, 1.0).abs()) > 0.0);
    }

    #[test]
    fn test_q8_dequant() {
        assert!((dequant_q8_0(0, 1.0) - 0.0).abs() < 1e-6);
        assert!(dequant_q8_0(127, 1.0) > 0.0);
    }

    #[test]
    fn test_iq_dequant() {
        assert!((dequant_iq1s(0, 1.0) - 0.0).abs() < 1e-6);
        assert!(dequant_iq4_nl(0x0F, 1.0) < 0.0);
    }

    #[test]
    fn test_dot_f32() {
        let x: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let y: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5).collect();
        let expected: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_f32(&x, &y) - expected).abs() < 1e-4);
    }

    #[test]
    fn test_flash_attention_basic() {
        // q=[1,2], k=[[1,0],[0,1]], v=[[10,0],[0,20]], head_dim=2, scale=1.
        let q = vec![1.0f32, 0.0];
        let k = vec![1.0f32, 0.0, 0.0, 1.0];
        let v = vec![10.0f32, 0.0, 0.0, 20.0];
        let scores = flash_attention_qk(&q, &k, 2, 1.0);
        assert_eq!(scores.len(), 2);
        assert!((scores[0] + scores[1] - 1.0).abs() < 1e-5);
        assert!(scores[0] > scores[1]);
        let out = flash_attention(&q, &k, &v, 2, 1.0);
        assert_eq!(out.len(), 2);
        // Output must be convex combination of V rows.
        assert!(out[0] > 5.0 && out[0] < 10.0);
        assert!(out[1] > 0.0 && out[1] < 10.0);
    }

    #[test]
    fn test_flash_attention_empty_guards() {
        assert!(flash_attention_qk(&[], &[1.0], 1, 1.0).is_empty());
        assert!(flash_attention(&[1.0], &[1.0], &[1.0], 0, 1.0).is_empty());
        assert!(flash_attention_output(&[1.0], &[0.5, 0.5], 1, 1).is_empty());
    }

    #[test]
    fn test_gemm_q8_matches_layout() {
        // Q8 has one byte per element: n_packed must equal n.
        let m = 2;
        let n = 4;
        let k = 4;
        let k_packed = (k + 1) / 2;
        let a: Vec<u8> = (0..m * k_packed).map(|i| (i % 16) as u8).collect();
        let b: Vec<u8> = (0..k * n).map(|i| (i % 127) as u8).collect();
        let params = GemmParams::new(m, n, k, QuantFormat::Q8_0);
        let mut c_scalar = vec![0.0f32; m * n];
        let mut c_simd = vec![0.0f32; m * n];
        gemm_scalar(&a, &b, &mut c_scalar, &params);
        gemm(&a, &b, &mut c_simd, &params);
        for i in 0..m * n {
            assert!((c_scalar[i] - c_simd[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn test_ternary_dot_uniform_scale() {
        let w = [1i8, 0, -1, 1, -1, 0, 1, 1];
        let x = [1.5f32, 2.0, 0.5, -3.0, 4.0, 1.0, 0.25, 2.0];
        let expected: f32 = w
            .iter()
            .zip(x.iter())
            .map(|(&a, &b)| (a as f32) * b * 0.5)
            .sum();
        assert!((ternary_dot(&w, &[0.5], &x) - expected).abs() < 1e-5);
        assert!((ternary_dot(&w, &[], &x) - expected / 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_ternary_dot_per_weight_scales() {
        let w = [1i8, -1, 0, 1, -1, 1, 0, -1, 1, 1, -1, 0, 1, -1, 1, 1];
        let x: Vec<f32> = (0..w.len()).map(|i| 0.125 * i as f32 - 0.5).collect();
        let s: Vec<f32> = (0..w.len()).map(|i| 0.25 + 0.05 * i as f32).collect();
        let expected: f32 = w
            .iter()
            .zip(x.iter())
            .zip(s.iter())
            .map(|((&a, &b), &c)| (a as f32) * c * b)
            .sum();
        assert!((ternary_dot(&w, &s, &x) - expected).abs() < 1e-4);
    }
}

/// C[m,n] = A[m,k] * B^T[m,n] where B is stored row-major as [n,k].
/// This matches GGUF weight layout (rows = output channels, cols = input).
/// Uses the AVX2 dot product when available.
pub fn matmul_f32(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(c.len(), m * n);
    // Output-column-major loop: B row is loaded once and A (m*k floats) stays
    // hot in L2 across the whole inner loop. The opposite order re-reads all of
    // B for every input row and was ~5x slower on the 0.6B prefill workload.
    for j in 0..n {
        let brow = &b[j * k..(j + 1) * k];
        for i in 0..m {
            c[i * n + j] = dot_f32(&a[i * k..(i + 1) * k], brow);
        }
    }
}

/// Row-sharded `matmul_f32`. Output rows are independent; the shared worker
/// pool reuses cores across the many projections in a prefill layer.
pub fn matmul_f32_parallel(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    threads: usize,
    priority: i32,
) {
    if threads <= 1
        || m == 0
        || n == 0
        || k == 0
        || a.len() < m * k
        || b.len() < n * k
        || c.len() < m * n
    {
        if a.len() >= m * k && b.len() >= n * k && c.len() >= m * n {
            matmul_f32(a, b, c, m, n, k);
        }
        return;
    }
    // Shard output columns so each worker reuses the full A block from cache.
    let chunk = (n + threads - 1) / threads;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_mut_ptr();
    let mut jobs = Vec::with_capacity(threads);
    for t in 0..threads {
        let start = t * chunk;
        let end = (start + chunk).min(n);
        if start >= end {
            break;
        }
        let cols = end - start;
        let a_p = parallel::SendConstPtr::new(a_ptr);
        let b_p = parallel::SendConstPtr::new(unsafe { b_ptr.add(start * k) });
        let c_p = parallel::SendPtr::new(unsafe { c_ptr.add(start) });
        jobs.push(move || {
            // SAFETY: each worker writes a disjoint column band of C.
            let arows = unsafe { std::slice::from_raw_parts(a_p.get(), m * k) };
            let bcols = unsafe { std::slice::from_raw_parts(b_p.get(), cols * k) };
            let ccols = unsafe { std::slice::from_raw_parts_mut(c_p.get(), m * n) };
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let mut j0 = 0usize;
                while j0 + 8 <= cols {
                    for i in 0..m {
                        let arow = &arows[i * k..(i + 1) * k];
                        let vals = unsafe {
                            dot8_f32_avx(
                                arow,
                                [
                                    &bcols[j0 * k..(j0 + 1) * k],
                                    &bcols[(j0 + 1) * k..(j0 + 2) * k],
                                    &bcols[(j0 + 2) * k..(j0 + 3) * k],
                                    &bcols[(j0 + 3) * k..(j0 + 4) * k],
                                    &bcols[(j0 + 4) * k..(j0 + 5) * k],
                                    &bcols[(j0 + 5) * k..(j0 + 6) * k],
                                    &bcols[(j0 + 6) * k..(j0 + 7) * k],
                                    &bcols[(j0 + 7) * k..(j0 + 8) * k],
                                ],
                            )
                        };
                        for d in 0..8 {
                            ccols[i * n + j0 + d] = vals[d];
                        }
                    }
                    j0 += 8;
                }
                let mut j = j0;
                while j + 4 <= cols {
                    for i in 0..m {
                        let arow = &arows[i * k..(i + 1) * k];
                        let vals = unsafe {
                            dot4_f32_avx(
                                arow,
                                &bcols[j * k..(j + 1) * k],
                                &bcols[(j + 1) * k..(j + 2) * k],
                                &bcols[(j + 2) * k..(j + 3) * k],
                                &bcols[(j + 3) * k..(j + 4) * k],
                            )
                        };
                        for d in 0..4 {
                            ccols[i * n + j + d] = vals[d];
                        }
                    }
                    j += 4;
                }
                for jj in j..cols {
                    let brow = &bcols[jj * k..(jj + 1) * k];
                    for i in 0..m {
                        ccols[i * n + jj] = dot_f32(&arows[i * k..(i + 1) * k], brow);
                    }
                }
                return;
            }
            for j in 0..cols {
                let brow = &bcols[j * k..(j + 1) * k];
                for i in 0..m {
                    ccols[i * n + j] = dot_f32(&arows[i * k..(i + 1) * k], brow);
                }
            }
        });
    }
    parallel::parallel_run(threads, priority, jobs);
}

/// C[m,n] += bias[n] (broadcast add).
pub fn add_bias(c: &mut [f32], bias: &[f32], m: usize, n: usize) {
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] += bias[j];
        }
    }
}

/// Compute attention scores S = softmax(QK^T * scale).
/// Layouts: q `[q_len, head_dim]`, k `[kv_len, head_dim]` row-major,
/// output `scores` `[q_len, kv_len]` row-major.
pub fn flash_attention_qk(q: &[f32], k: &[f32], head_dim: usize, scale: f32) -> Vec<f32> {
    if head_dim == 0 || q.is_empty() || k.is_empty() {
        return Vec::new();
    }
    let q_rows = q.len() / head_dim;
    let k_rows = k.len() / head_dim;
    if q_rows == 0 || k_rows == 0 {
        return Vec::new();
    }
    let mut scores = vec![0.0f32; q_rows * k_rows];
    for i in 0..q_rows {
        let q_row = &q[i * head_dim..(i + 1) * head_dim];
        for j in 0..k_rows {
            let k_row = &k[j * head_dim..(j + 1) * head_dim];
            scores[i * k_rows + j] = dot_f32(q_row, k_row) * scale;
        }
    }
    // Stable softmax per query row.
    for i in 0..q_rows {
        let row_start = i * k_rows;
        let row_end = row_start + k_rows;
        let mut row_max = f32::NEG_INFINITY;
        for j in row_start..row_end {
            row_max = row_max.max(scores[j]);
        }
        let mut exp_sum = 0.0f32;
        for j in row_start..row_end {
            scores[j] = (scores[j] - row_max).exp();
            exp_sum += scores[j];
        }
        let inv = 1.0 / exp_sum.max(f32::MIN_POSITIVE);
        for j in row_start..row_end {
            scores[j] *= inv;
        }
    }
    scores
}

/// Compute attention output O = Scores @ V.
/// Layouts: `scores` `[q_len, kv_len]` row-major (as returned by
/// `flash_attention_qk`), v `[kv_len, head_dim]` row-major,
/// output `[q_len, head_dim]` row-major.
pub fn flash_attention_output(
    v: &[f32],
    scores: &[f32],
    head_dim: usize,
    q_len: usize,
) -> Vec<f32> {
    if head_dim == 0 || q_len == 0 || v.is_empty() || scores.is_empty() {
        return Vec::new();
    }
    let kv_len = v.len() / head_dim;
    if kv_len == 0 || scores.len() != q_len * kv_len {
        return Vec::new();
    }
    let mut output = vec![0.0f32; q_len * head_dim];
    for i in 0..q_len {
        for t in 0..kv_len {
            let s = scores[i * kv_len + t];
            if s == 0.0 {
                continue;
            }
            let v_off = t * head_dim;
            let o_off = i * head_dim;
            for d in 0..head_dim {
                output[o_off + d] += s * v[v_off + d];
            }
        }
    }
    output
}

/// Fused single-head FlashAttention: softmax(QK^T * scale) @ V.
/// Same layouts as the split helpers above.
pub fn flash_attention(q: &[f32], k: &[f32], v: &[f32], head_dim: usize, scale: f32) -> Vec<f32> {
    let scores = flash_attention_qk(q, k, head_dim, scale);
    if scores.is_empty() {
        return Vec::new();
    }
    let q_len = q.len() / head_dim;
    flash_attention_output(v, &scores, head_dim, q_len)
}

/// Tiled online-softmax FlashAttention. Q:[q_len,d] K/V:[kv_len,d] -> O:[q_len,d].
/// Uses 64x128 tiles and O(1) workspace beyond the output (no q_len*kv_len matrix).
/// `causal`: query i attends only to keys t <= i.
/// Causal attention where query `i` may attend keys `t <= i + causal_offset`.
pub fn flash_attention_masked_offset(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    causal_offset: usize,
) -> Vec<f32> {
    flash_attention_impl(q, k, v, q_len, kv_len, head_dim, scale, Some(causal_offset))
}

/// Tiled FlashAttention; `causal = true` masks keys `t > i`.
pub fn flash_attention_masked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    causal: bool,
) -> Vec<f32> {
    flash_attention_impl(
        q,
        k,
        v,
        q_len,
        kv_len,
        head_dim,
        scale,
        if causal { Some(0) } else { None },
    )
}

fn flash_attention_impl(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    causal_offset: Option<usize>,
) -> Vec<f32> {
    const Q_TILE: usize = 64;
    const K_TILE: usize = 128;
    if q_len == 0 || kv_len == 0 || head_dim == 0 {
        return Vec::new();
    }
    if q.len() < q_len * head_dim || k.len() < kv_len * head_dim || v.len() < kv_len * head_dim {
        return Vec::new();
    }
    let mut out = vec![0.0f32; q_len * head_dim];
    let mut scores = vec![0.0f32; Q_TILE * K_TILE];
    let mut m = vec![f32::NEG_INFINITY; Q_TILE];
    let mut l = vec![0.0f32; Q_TILE];
    let mut acc = vec![0.0f32; Q_TILE * head_dim];

    for qt in (0..q_len).step_by(Q_TILE) {
        let qs = (q_len - qt).min(Q_TILE);
        for qi in 0..qs {
            m[qi] = f32::NEG_INFINITY;
            l[qi] = 0.0;
        }
        for a in acc.iter_mut().take(qs * head_dim) {
            *a = 0.0;
        }
        for kt in (0..kv_len).step_by(K_TILE) {
            let ks = (kv_len - kt).min(K_TILE);
            for qi in 0..qs {
                let gi = qt + qi;
                let qrow = &q[gi * head_dim..(gi + 1) * head_dim];
                let srow = &mut scores[qi * K_TILE..qi * K_TILE + ks];
                for kj in 0..ks {
                    let gt = kt + kj;
                    let krow = &k[gt * head_dim..(gt + 1) * head_dim];
                    let mut s = dot_f32(qrow, krow) * scale;
                    if let Some(offset) = causal_offset {
                        if gt > gi + offset {
                            s = f32::NEG_INFINITY;
                        }
                    }
                    srow[kj] = s;
                }
            }
            for qi in 0..qs {
                let srow = &scores[qi * K_TILE..qi * K_TILE + ks];
                let mut row_max = f32::NEG_INFINITY;
                for &s in srow {
                    if s > row_max {
                        row_max = s;
                    }
                }
                let m_new = if m[qi] > row_max { m[qi] } else { row_max };
                if m_new == f32::NEG_INFINITY {
                    continue;
                }
                let alpha = (m[qi] - m_new).exp();
                let arow = &mut acc[qi * head_dim..(qi + 1) * head_dim];
                if alpha != 1.0 {
                    for a in arow.iter_mut() {
                        *a *= alpha;
                    }
                }
                let mut sum_p = 0.0f32;
                for kj in 0..ks {
                    let p = (srow[kj] - m_new).exp();
                    if p == 0.0 {
                        continue;
                    }
                    sum_p += p;
                    let gt = kt + kj;
                    let vrow = &v[gt * head_dim..(gt + 1) * head_dim];
                    for d in 0..head_dim {
                        arow[d] += p * vrow[d];
                    }
                }
                l[qi] = l[qi] * alpha + sum_p;
                m[qi] = m_new;
            }
        }
        for qi in 0..qs {
            let gi = qt + qi;
            let inv = if l[qi] > 0.0 { 1.0 / l[qi] } else { 0.0 };
            for d in 0..head_dim {
                out[gi * head_dim + d] = acc[qi * head_dim + d] * inv;
            }
        }
    }
    out
}

fn rmsnorm_scalar_range(x: &mut [f32], weight: &[f32], inv: f32) {
    for i in 0..x.len() {
        let w = if i < weight.len() { weight[i] } else { 1.0 };
        x[i] = x[i] * inv * w;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm_avx2(x: &mut [f32], weight: &[f32], inv: f32) {
    use std::arch::x86_64::*;
    let invv = _mm256_set1_ps(inv);
    let mut i = 0;
    while i + 8 <= x.len() {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let wv = _mm256_loadu_ps(weight.as_ptr().add(i));
        let r = _mm256_mul_ps(_mm256_mul_ps(xv, invv), wv);
        _mm256_storeu_ps(x.as_mut_ptr().add(i), r);
        i += 8;
    }
    rmsnorm_scalar_range(&mut x[i..], &weight[i..], inv);
}

/// x[i] = x[i] / sqrt(sum(x^2)/n + eps) * weight[i].
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    if weight.len() < n {
        rmsnorm_scalar_range(x, weight, inv);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { rmsnorm_avx2(x, weight, inv) };
            return;
        }
    }
    rmsnorm_scalar_range(x, weight, inv);
}

fn rope_scalar_range(x: &mut [f32], head_dim: usize, pos: usize, theta: f32, mut i: usize) {
    let hd = head_dim as f32;
    while i + 1 < head_dim && i + 1 < x.len() {
        let freq = theta.powf(-(i as f32) / hd);
        let angle = pos as f32 * freq;
        let c = angle.cos();
        let s = angle.sin();
        let x0 = x[i];
        let x1 = x[i + 1];
        x[i] = x0 * c - x1 * s;
        x[i + 1] = x0 * s + x1 * c;
        i += 2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rope_avx2(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    use std::arch::x86_64::*;
    let hd = head_dim as f32;
    let pf = pos as f32;
    let mut i = 0;
    while i + 8 <= head_dim && i + 8 <= x.len() {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let mut c = [0.0f32; 4];
        let mut s = [0.0f32; 4];
        for k in 0..4 {
            let idx = i + 2 * k;
            let freq = theta.powf(-(idx as f32) / hd);
            let angle = pf * freq;
            c[k] = angle.cos();
            s[k] = angle.sin();
        }
        let cv = _mm256_set_ps(c[3], c[2], c[3], c[2], c[1], c[0], c[1], c[0]);
        let sv = _mm256_set_ps(s[3], s[2], s[3], s[2], s[1], s[0], s[1], s[0]);
        let evens = _mm256_shuffle_ps(v, v, 0x88);
        let odds = _mm256_shuffle_ps(v, v, 0xDD);
        let new_e = _mm256_sub_ps(_mm256_mul_ps(evens, cv), _mm256_mul_ps(odds, sv));
        let new_o = _mm256_add_ps(_mm256_mul_ps(evens, sv), _mm256_mul_ps(odds, cv));
        let rotated = _mm256_unpacklo_ps(new_e, new_o);
        _mm256_storeu_ps(x.as_mut_ptr().add(i), rotated);
        i += 8;
    }
    rope_scalar_range(x, head_dim, pos, theta, i);
}

/// Rotate adjacent pairs (i, i+1) by angle = pos * theta^(-i/head_dim).
/// Matches graph::attention::apply_rope semantics.
pub fn rope_inplace(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    if head_dim == 0 {
        return;
    }
    // `x` is a concatenated `[heads, head_dim]` Q/K projection. Rotate each
    // head independently; rotating only `0..head_dim` leaves every other head
    // untouched and silently corrupts attention for positions > 0.
    for head in x.chunks_exact_mut(head_dim) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe { rope_avx2(head, head_dim, pos, theta) };
                continue;
            }
        }
        rope_scalar_range(head, head_dim, pos, theta, 0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exp256_ps(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let ln2 = _mm256_set1_ps(0.6931471805599453);
    let log2e = _mm256_set1_ps(1.4426950408889634);
    let n = _mm256_cvtepi32_ps(_mm256_cvtps_epi32(_mm256_mul_ps(x, log2e)));
    let nc = _mm256_cvtps_epi32(_mm256_max_ps(
        _mm256_min_ps(n, _mm256_set1_ps(126.0)),
        _mm256_set1_ps(-126.0),
    ));
    let r = _mm256_sub_ps(x, _mm256_mul_ps(n, ln2));
    let mut p = _mm256_set1_ps(1.0 / 720.0);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(0.5));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0));
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(nc, _mm256_set1_epi32(127)),
        23,
    ));
    _mm256_mul_ps(p, scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn silu_mul_avx2(out: &mut [f32], gate: &[f32], up: &[f32]) {
    use std::arch::x86_64::*;
    let n = out.len().min(gate.len()).min(up.len());
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    let thr = _mm256_set1_ps(20.0);
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let mut i = 0;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.as_ptr().add(i));
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        let bad = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(g, abs_mask), thr, _CMP_GT_OQ));
        if bad != 0 {
            for j in 0..8 {
                let z = gate[i + j];
                out[i + j] = (z / (1.0 + (-z).exp())) * up[i + j];
            }
        } else {
            let e = exp256_ps(_mm256_sub_ps(zero, g));
            let sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
            let o = _mm256_mul_ps(_mm256_mul_ps(g, sig), u);
            _mm256_storeu_ps(out.as_mut_ptr().add(i), o);
        }
        i += 8;
    }
    while i < n {
        let z = gate[i];
        out[i] = (z / (1.0 + (-z).exp())) * up[i];
        i += 1;
    }
}

/// out[i] = silu(gate[i]) * up[i], silu(z) = z / (1 + exp(-z)).
pub fn silu_mul_into(out: &mut [f32], gate: &[f32], up: &[f32]) {
    let n = out.len().min(gate.len()).min(up.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { silu_mul_avx2(&mut out[..n], &gate[..n], &up[..n]) };
            return;
        }
    }
    for i in 0..n {
        let z = gate[i];
        out[i] = (z / (1.0 + (-z).exp())) * up[i];
    }
}

#[cfg(test)]
mod fused_kernel_tests {
    use super::*;

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn test_flash_attention_causal_offset() {
        let (q_len, kv_len, head_dim, offset) = (3usize, 6usize, 2usize, 2usize);
        let q = pseudo(q_len * head_dim, 7);
        let k = pseudo(kv_len * head_dim, 11);
        let v = pseudo(kv_len * head_dim, 13);
        let got = flash_attention_masked_offset(&q, &k, &v, q_len, kv_len, head_dim, 1.0, offset);
        for i in 0..q_len {
            let mut scores = vec![f32::NEG_INFINITY; kv_len];
            for t in 0..kv_len {
                if t > i + offset {
                    continue;
                }
                scores[t] = dot_f32(
                    &q[i * head_dim..(i + 1) * head_dim],
                    &k[t * head_dim..(t + 1) * head_dim],
                );
            }
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores
                .iter()
                .map(|&s| {
                    if s == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (s - mx).exp()
                    }
                })
                .collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let mut expected = 0.0f32;
                for (t, &p) in exps.iter().enumerate() {
                    expected += p / sum * v[t * head_dim + d];
                }
                assert!((got[i * head_dim + d] - expected).abs() < 1e-3);
            }
        }
    }

    fn attention_scalar(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        causal: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; q_len * head_dim];
        for i in 0..q_len {
            let mut scores = vec![f32::NEG_INFINITY; kv_len];
            for t in 0..kv_len {
                if causal && t > i {
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[i * head_dim + d] * k[t * head_dim + d];
                }
                scores[t] = dot * scale;
            }
            let mut mx = f32::NEG_INFINITY;
            for &s in &scores {
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = if *s == f32::NEG_INFINITY {
                    0.0
                } else {
                    (*s - mx).exp()
                };
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for t in 0..kv_len {
                let p = scores[t] * inv;
                if p == 0.0 {
                    continue;
                }
                for d in 0..head_dim {
                    out[i * head_dim + d] += p * v[t * head_dim + d];
                }
            }
        }
        out
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "index {}: {} vs {} (diff {})",
                i,
                x,
                y,
                (x - y).abs()
            );
        }
    }

    #[test]
    fn test_masked_attention_matches_reference_and_flash() {
        let (q_len, kv_len, d) = (10, 7, 8);
        let scale = 1.0 / (d as f32).sqrt();
        let q = pseudo(q_len * d, 1);
        let k = pseudo(kv_len * d, 2);
        let v = pseudo(kv_len * d, 3);
        let got = flash_attention_masked(&q, &k, &v, q_len, kv_len, d, scale, false);
        assert_close(
            &got,
            &attention_scalar(&q, &k, &v, q_len, kv_len, d, scale, false),
            1e-3,
        );
        assert_close(&got, &flash_attention(&q, &k, &v, d, scale), 1e-3);
    }

    #[test]
    fn test_masked_attention_causal() {
        let (q_len, kv_len, d) = (13, 5, 8);
        let scale = 1.0 / (d as f32).sqrt();
        let q = pseudo(q_len * d, 11);
        let k = pseudo(kv_len * d, 12);
        let v = pseudo(kv_len * d, 13);
        let got = flash_attention_masked(&q, &k, &v, q_len, kv_len, d, scale, true);
        assert_close(
            &got,
            &attention_scalar(&q, &k, &v, q_len, kv_len, d, scale, true),
            1e-3,
        );
    }

    #[test]
    fn test_masked_attention_tiles_and_causal() {
        let (q_len, kv_len, d) = (70, 130, 16);
        let scale = 1.0 / (d as f32).sqrt();
        let q = pseudo(q_len * d, 21);
        let k = pseudo(kv_len * d, 22);
        let v = pseudo(kv_len * d, 23);
        let got_nc = flash_attention_masked(&q, &k, &v, q_len, kv_len, d, scale, false);
        assert_close(
            &got_nc,
            &attention_scalar(&q, &k, &v, q_len, kv_len, d, scale, false),
            1e-3,
        );
        assert_close(&got_nc, &flash_attention(&q, &k, &v, d, scale), 1e-3);
        let got_c = flash_attention_masked(&q, &k, &v, q_len, kv_len, d, scale, true);
        assert_close(
            &got_c,
            &attention_scalar(&q, &k, &v, q_len, kv_len, d, scale, true),
            1e-3,
        );
    }

    #[test]
    fn test_rmsnorm_matches_scalar() {
        for (eps, seed) in [(1e-6f32, 31u32), (1e-3, 32), (0.0, 33)] {
            let x0 = pseudo(37, seed);
            let w = pseudo(37, seed + 100);
            let mut got = x0.clone();
            rmsnorm_inplace(&mut got, &w, eps);
            let n = x0.len();
            let ss: f32 = x0.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / n as f32 + eps).sqrt();
            let want: Vec<f32> = x0
                .iter()
                .enumerate()
                .map(|(i, &v)| v * inv * w[i])
                .collect();
            assert_close(&got, &want, 1e-4);
        }
        let mut z = vec![0.0f32; 8];
        let w = vec![1.0f32; 8];
        rmsnorm_inplace(&mut z, &w, 1e-5);
        assert_close(&z, &vec![0.0f32; 8], 1e-6);
    }

    #[test]
    fn test_rope_matches_scalar() {
        for head_dim in [8usize, 16, 10] {
            for pos in [0usize, 3, 17] {
                let x0 = pseudo(head_dim, 41 + head_dim as u32);
                let mut got = x0.clone();
                rope_inplace(&mut got, head_dim, pos, 10000.0);
                let mut want = x0.clone();
                let hd = head_dim as f32;
                let mut i = 0;
                while i + 1 < head_dim {
                    let freq = 10000.0f32.powf(-(i as f32) / hd);
                    let angle = pos as f32 * freq;
                    let c = angle.cos();
                    let s = angle.sin();
                    let a = want[i];
                    let b = want[i + 1];
                    want[i] = a * c - b * s;
                    want[i + 1] = a * s + b * c;
                    i += 2;
                }
                assert_close(&got, &want, 1e-4);
            }
        }
    }

    #[test]
    fn test_silu_mul_matches_scalar() {
        let mut gate = pseudo(64, 51);
        gate[7] = 25.0;
        gate[20] = -25.0;
        let up = pseudo(64, 52);
        let mut got = vec![0.0f32; 64];
        silu_mul_into(&mut got, &gate, &up);
        let want: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(z, u)| (z / (1.0 + (-z).exp())) * u)
            .collect();
        assert_close(&got, &want, 1e-3);
    }
}

// ---------------------------------------------------------------------------
// Paged attention (block-table K/V) decode + prefill kernels.
//
// Physical KV layout (shared by both kernels):
//   For physical block `b`, token slot `t` within that block, kv head `h`,
//   and channel `d`:
//       index = ((b * tokens_per_block + t) * kv_dim) + h * head_dim + d
//   where `kv_dim = num_kv_heads * head_dim` is the per-token KV stride.
//
// Logical token `t` maps to physical block `block_table[t / tokens_per_block]`.
// Grouped-query attention maps query head `h` to kv head `h / kv_mul`, where
// `kv_mul = num_heads / num_kv_heads` (contiguous groups). This matches the
// repeat_interleave behaviour of HuggingFace and llama.cpp.
//
// These are portable software references (the AVX2 fast path comes from
// `dot_f32` used for every QK product) and are intended to mirror the layout a
// future device kernel will consume.
// ---------------------------------------------------------------------------

/// Map a query head to its KV head for grouped-query attention.
///
/// Query heads are grouped contiguously: heads `g * kv_mul .. (g + 1) * kv_mul`
/// all read kv head `g`, with `kv_mul = num_heads / num_kv_heads`. This is the
/// layout used by HuggingFace (`repeat_interleave`) and llama.cpp; using
/// `h % num_kv_heads` interleaves the groups and silently corrupts attention.
#[inline]
pub fn kv_head_for_query(h: usize, num_heads: usize, num_kv_heads: usize) -> usize {
    if num_kv_heads == 0 {
        return 0;
    }
    let kv_mul = (num_heads / num_kv_heads).max(1);
    h / kv_mul
}

/// Online-softmax attention for a single query row over logical tokens
/// `0..=max_token`. Uses O(head_dim) workspace and never materializes a score
/// vector. Missing / short blocks and non-finite scores are skipped.
#[inline]
fn paged_attention_head(
    q_row: &[f32],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    kv_head: usize,
    max_token: usize,
    scale: f32,
) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY; // running max score
    let mut l = 0.0f32; // running sum of exp(score - m)
    let mut acc = vec![0.0f32; head_dim]; // running (unnormalized) output

    let h_off = kv_head * head_dim;
    for t in 0..=max_token {
        let block_idx = t / tokens_per_block;
        if block_idx >= block_table.len() {
            continue; // logical block not present in the table
        }
        let phys = block_table[block_idx];
        let tok = t - block_idx * tokens_per_block; // t % tokens_per_block

        // Defensive index math: a bogus physical block must never panic or
        // wrap around into a different token's data.
        let base = phys
            .checked_mul(tokens_per_block)
            .and_then(|v| v.checked_add(tok))
            .and_then(|v| v.checked_mul(kv_dim))
            .and_then(|v| v.checked_add(h_off));
        let base = match base {
            Some(b) => b,
            None => continue,
        };
        let end = match base.checked_add(head_dim) {
            Some(e) => e,
            None => continue,
        };
        if end > k_blocks.len() || end > v_blocks.len() {
            continue; // missing / short physical block
        }

        let score = dot_f32(q_row, &k_blocks[base..end]) * scale;
        if !score.is_finite() {
            continue;
        }

        let m_new = if score > m { score } else { m };
        let alpha = (m - m_new).exp(); // 0.0 on the first token, 1.0 when unchanged
        let p = (score - m_new).exp(); // in (0, 1]

        if alpha != 1.0 && l > 0.0 {
            for a in acc.iter_mut() {
                *a *= alpha;
            }
        }
        for d in 0..head_dim {
            acc[d] += p * v_blocks[base + d];
        }
        l = l * alpha + p;
        m = m_new;
    }

    if l > 0.0 {
        let inv = 1.0 / l;
        for a in acc.iter_mut() {
            *a *= inv;
        }
    }
    // If no token was attended, `acc` stays all zeros.
    acc
}

/// Paged-attention decode step (single query token per head).
///
/// `q` is `[num_heads, head_dim]`. K/V are stored in the flat paged layout
/// documented above; `block_table[t / tokens_per_block]` gives the physical
/// block for logical token `t`. Query head `h` reads kv head `h / kv_mul`
/// (GQA). Scores are formed for `t in 0..=pos` with an online-stable softmax,
/// and the output is the weighted sum of V, returned as `[num_heads, head_dim]`.
///
/// Memory is O(head_dim) per head — there is no `[heads, pos]` score matrix.
/// Zero/invalid dimensions yield an empty vector; missing or short physical
/// blocks are skipped.
pub fn paged_attention_decode(
    q: &[f32],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
    scale: f32,
) -> Vec<f32> {
    if tokens_per_block == 0 || head_dim == 0 || kv_dim == 0 || num_heads == 0 || num_kv_heads == 0
    {
        return Vec::new();
    }
    if kv_dim < num_kv_heads * head_dim {
        return Vec::new();
    }
    let q_needed = num_heads * head_dim;
    if q.len() < q_needed {
        return Vec::new();
    }

    let mut out = vec![0.0f32; q_needed];
    for h in 0..num_heads {
        let q_row = &q[h * head_dim..(h + 1) * head_dim];
        let kv_head = kv_head_for_query(h, num_heads, num_kv_heads);
        let o = paged_attention_head(
            q_row,
            k_blocks,
            v_blocks,
            block_table,
            tokens_per_block,
            kv_dim,
            head_dim,
            kv_head,
            pos,
            scale,
        );
        out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&o);
    }
    out
}

/// Paged-attention decode that also returns per-token attention mass.
///
/// `scores[t]` is the mean (across heads) softmax probability assigned to
/// gathered token `t` (`0..=pos`). This is the signal used by NVE's
/// attention-guided KV filter: tokens with persistently high mass are pinned,
/// low-mass tokens are candidates for compaction. The output is identical to
/// [`paged_attention_decode`] (two-pass softmax instead of online softmax).
pub fn paged_attention_decode_with_scores(
    q: &[f32],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
    scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = pos.saturating_add(1);
    let empty = (Vec::new(), vec![0.0f32; n]);
    if tokens_per_block == 0
        || head_dim == 0
        || kv_dim == 0
        || num_heads == 0
        || num_kv_heads == 0
        || kv_dim < num_kv_heads * head_dim
        || q.len() < num_heads * head_dim
    {
        return empty;
    }

    let mut out = vec![0.0f32; num_heads * head_dim];
    let mut mass = vec![0.0f32; n];
    let h_off_step = head_dim;

    for h in 0..num_heads {
        let q_row = &q[h * head_dim..(h + 1) * head_dim];
        let kv_head = kv_head_for_query(h, num_heads, num_kv_heads);
        let h_off = kv_head * h_off_step;

        // One pass to gather scores and K/V base offsets.
        let mut raw = Vec::with_capacity(n);
        let mut bases: Vec<Option<usize>> = Vec::with_capacity(n);
        for t in 0..n {
            let block_idx = t / tokens_per_block;
            let phys = match block_table.get(block_idx) {
                Some(p) => *p,
                None => {
                    raw.push(f32::NEG_INFINITY);
                    bases.push(None);
                    continue;
                }
            };
            let tok = t - block_idx * tokens_per_block;
            let kbase = match phys
                .checked_mul(tokens_per_block)
                .and_then(|v| v.checked_add(tok))
                .and_then(|v| v.checked_mul(kv_dim))
                .and_then(|v| v.checked_add(h_off))
            {
                Some(b) => b,
                None => {
                    raw.push(f32::NEG_INFINITY);
                    bases.push(None);
                    continue;
                }
            };
            if kbase
                .checked_add(head_dim)
                .map_or(true, |e| e > k_blocks.len() || e > v_blocks.len())
            {
                raw.push(f32::NEG_INFINITY);
                bases.push(None);
                continue;
            }
            let score = dot_f32(q_row, &k_blocks[kbase..kbase + head_dim]) * scale;
            raw.push(if score.is_finite() {
                score
            } else {
                f32::NEG_INFINITY
            });
            bases.push(Some(kbase));
        }

        let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            continue;
        }
        let exps: Vec<f32> = raw
            .iter()
            .map(|&s| if s.is_finite() { (s - max).exp() } else { 0.0 })
            .collect();
        let sum: f32 = exps.iter().sum();
        if sum <= 0.0 {
            continue;
        }
        for (t, (&e, base)) in exps.iter().zip(&bases).enumerate() {
            let p = e / sum;
            mass[t] += p;
            if let Some(vbase) = base {
                let v = &v_blocks[*vbase..*vbase + head_dim];
                let o = &mut out[h * head_dim..(h + 1) * head_dim];
                for d in 0..head_dim {
                    o[d] += p * v[d];
                }
            }
        }
    }
    for m in mass.iter_mut() {
        *m /= num_heads as f32;
    }
    (out, mass)
}

/// Paged-attention prefill (multiple query tokens, causal).
///
/// `q` is `[q_len, num_heads, head_dim]` and the result has the same shape.
/// Query `i` sits at global position `start_pos + i` and may attend logical
/// tokens `t <= start_pos + i` (causal masking with an offset). K/V use the
/// same paged flat layout as [`paged_attention_decode`], and head `h` again
/// reads kv head `h / kv_mul` (contiguous GQA groups).
///
/// Each `(query, head)` runs a flash-style online softmax with only
/// O(head_dim) workspace; no score matrix is allocated. Invalid dimensions
/// produce an empty vector and missing/short blocks are skipped.
pub fn paged_attention_prefill(
    q: &[f32],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    q_len: usize,
    start_pos: usize,
    scale: f32,
) -> Vec<f32> {
    if q_len == 0
        || tokens_per_block == 0
        || head_dim == 0
        || kv_dim == 0
        || num_heads == 0
        || num_kv_heads == 0
    {
        return Vec::new();
    }
    if kv_dim < num_kv_heads * head_dim {
        return Vec::new();
    }
    let q_needed = q_len
        .checked_mul(num_heads)
        .and_then(|v| v.checked_mul(head_dim));
    let q_needed = match q_needed {
        Some(n) => n,
        None => return Vec::new(),
    };
    if q.len() < q_needed {
        return Vec::new();
    }

    let mut out = vec![0.0f32; q_needed];
    for i in 0..q_len {
        let global_pos = match start_pos.checked_add(i) {
            Some(p) => p,
            None => continue,
        };
        for h in 0..num_heads {
            let q_off = (i * num_heads + h) * head_dim;
            let q_row = &q[q_off..q_off + head_dim];
            let kv_head = kv_head_for_query(h, num_heads, num_kv_heads);
            let o = paged_attention_head(
                q_row,
                k_blocks,
                v_blocks,
                block_table,
                tokens_per_block,
                kv_dim,
                head_dim,
                kv_head,
                global_pos,
                scale,
            );
            out[q_off..q_off + head_dim].copy_from_slice(&o);
        }
    }
    out
}

#[cfg(test)]
mod paged_attention_tests {
    use super::*;

    #[test]
    fn attention_with_scores_matches_decode_and_sums_to_one() {
        let tpb = 4usize;
        let kv_dim = 8usize;
        let head_dim = 8usize;
        let n_blocks = 3usize;
        let k = pseudo(tpb * kv_dim * n_blocks, 7);
        let v = pseudo(tpb * kv_dim * n_blocks, 11);
        let q = pseudo(head_dim, 13);
        let table = vec![0usize, 1, 2];
        let a = paged_attention_decode(&q, &k, &v, &table, tpb, kv_dim, head_dim, 1, 1, 9, 1.0);
        let (b, scores) = paged_attention_decode_with_scores(
            &q, &k, &v, &table, tpb, kv_dim, head_dim, 1, 1, 9, 1.0,
        );
        assert_close(&a, &b, 1e-4);
        assert_eq!(scores.len(), 10);
        let sum: f32 = scores.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "mass sum = {sum}");
        assert!(scores.iter().all(|&s| s >= 0.0 && s <= 1.0));
    }

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 23) as f32) * 0.5
            })
            .collect()
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "index {}: {} vs {} (diff {})",
                i,
                x,
                y,
                (x - y).abs()
            );
        }
    }

    // Straight, non-paged-online scalar reference using the exact same flat
    // layout, block table, GQA mapping and token skipping rules.
    fn scalar_head(
        q: &[f32],
        k_blocks: &[f32],
        v_blocks: &[f32],
        block_table: &[usize],
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        kv_head: usize,
        max_token: usize,
        scale: f32,
    ) -> Vec<f32> {
        let mut entries: Vec<(f32, usize)> = Vec::new(); // (score, base offset)
        for t in 0..=max_token {
            let block_idx = t / tokens_per_block;
            if block_idx >= block_table.len() {
                continue;
            }
            let phys = block_table[block_idx];
            let tok = t % tokens_per_block;
            let base = (phys * tokens_per_block + tok) * kv_dim + kv_head * head_dim;
            if base + head_dim > k_blocks.len() || base + head_dim > v_blocks.len() {
                continue;
            }
            let s: f32 = (0..head_dim).map(|d| q[d] * k_blocks[base + d]).sum();
            entries.push((s * scale, base));
        }
        if entries.is_empty() {
            return vec![0.0f32; head_dim];
        }
        let mx = entries
            .iter()
            .map(|e| e.0)
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = entries.iter().map(|e| (e.0 - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut out = vec![0.0f32; head_dim];
        for d in 0..head_dim {
            for (j, e) in entries.iter().enumerate() {
                out[d] += (exps[j] / sum) * v_blocks[e.1 + d];
            }
        }
        out
    }

    fn scalar_decode(
        q: &[f32],
        k_blocks: &[f32],
        v_blocks: &[f32],
        block_table: &[usize],
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        pos: usize,
        scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; num_heads * head_dim];
        for h in 0..num_heads {
            let row = &q[h * head_dim..(h + 1) * head_dim];
            let o = scalar_head(
                row,
                k_blocks,
                v_blocks,
                block_table,
                tokens_per_block,
                kv_dim,
                head_dim,
                kv_head_for_query(h, num_heads, num_kv_heads),
                pos,
                scale,
            );
            out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&o);
        }
        out
    }

    fn scalar_prefill(
        q: &[f32],
        k_blocks: &[f32],
        v_blocks: &[f32],
        block_table: &[usize],
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        q_len: usize,
        start_pos: usize,
        scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; q_len * num_heads * head_dim];
        for i in 0..q_len {
            for h in 0..num_heads {
                let off = (i * num_heads + h) * head_dim;
                let o = scalar_head(
                    &q[off..off + head_dim],
                    k_blocks,
                    v_blocks,
                    block_table,
                    tokens_per_block,
                    kv_dim,
                    head_dim,
                    kv_head_for_query(h, num_heads, num_kv_heads),
                    start_pos + i,
                    scale,
                );
                out[off..off + head_dim].copy_from_slice(&o);
            }
        }
        out
    }

    struct Fixture {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        table: Vec<usize>,
        tpb: usize,
        kv_dim: usize,
        head_dim: usize,
        nh: usize,
        nkv: usize,
        scale: f32,
    }

    // 4 heads, 2 kv heads, 3 physical blocks of 4 tokens, shuffled table.
    fn fixture(q_count: usize, seed: u32) -> Fixture {
        let tpb = 4usize;
        let blocks = 3usize;
        let head_dim = 8usize;
        let nh = 4usize;
        let nkv = 2usize;
        let kv_dim = nkv * head_dim;
        let q = pseudo(q_count * nh * head_dim, seed);
        let per_block = tpb * kv_dim;
        let k = pseudo(blocks * per_block, seed + 1);
        let v = pseudo(blocks * per_block, seed + 2);
        let table = vec![2usize, 0, 1]; // exercise logical -> physical mapping
        let scale = 1.0 / (head_dim as f32).sqrt();
        Fixture {
            q,
            k,
            v,
            table,
            tpb,
            kv_dim,
            head_dim,
            nh,
            nkv,
            scale,
        }
    }

    #[test]
    fn test_paged_attention_decode_matches_scalar_reference() {
        let f = fixture(1, 7);
        let pos = 9usize; // spans all three logical blocks
        let got = paged_attention_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, pos, f.scale,
        );
        let want = scalar_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, pos, f.scale,
        );
        assert_eq!(got.len(), f.nh * f.head_dim);
        assert_close(&got, &want, 1e-4);
    }

    #[test]
    fn test_paged_attention_decode_gqa_head_sharing() {
        let mut f = fixture(1, 21);
        // With 4 query heads and 2 kv heads, kv_mul = 2: heads 0 and 1 both
        // read kv head 0. Give them identical q, so their outputs must match.
        let d = f.head_dim;
        let src = f.q[d..2 * d].to_vec();
        f.q[0..d].copy_from_slice(&src);
        let got = paged_attention_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, 7, f.scale,
        );
        assert_close(&got[0..d], &got[d..2 * d], 0.0);
        // A query head on a different kv head must not collapse into them.
        assert!(
            got[0..d]
                .iter()
                .zip(&got[2 * d..3 * d])
                .any(|(a, b)| (a - b).abs() > 1e-6),
            "distinct kv groups unexpectedly produced identical output"
        );
        // Also agrees with the reference with the shared query.
        let want = scalar_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, 7, f.scale,
        );
        assert_close(&got, &want, 1e-4);
    }

    #[test]
    fn test_paged_attention_prefill_causal_offset() {
        let q_len = 3usize;
        let start_pos = 5usize; // queries attend t <= 5, 6, 7
        let f = fixture(q_len, 33);
        let got = paged_attention_prefill(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, q_len, start_pos,
            f.scale,
        );
        let want = scalar_prefill(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, q_len, start_pos,
            f.scale,
        );
        assert_eq!(got.len(), q_len * f.nh * f.head_dim);
        assert_close(&got, &want, 1e-4);
    }

    #[test]
    fn test_paged_attention_missing_blocks_are_skipped() {
        let mut f = fixture(1, 41);
        // Point logical block 1 at a non-existent physical block; that block's
        // four tokens must be skipped by both kernel and reference.
        f.table[1] = 99;
        let pos = 7usize;
        let got = paged_attention_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, pos, f.scale,
        );
        let want = scalar_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, pos, f.scale,
        );
        assert_close(&got, &want, 1e-4);
        assert!(got.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_paged_attention_edge_guards() {
        let f = fixture(1, 51);
        // Zero dimensions / empty inputs.
        assert!(paged_attention_decode(
            &[],
            &f.k,
            &f.v,
            &f.table,
            0,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            3,
            f.scale,
        )
        .is_empty());
        assert!(paged_attention_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, 0, f.nh, f.nkv, 3, f.scale,
        )
        .is_empty());
        assert!(paged_attention_decode(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, 0, f.nkv, 3, f.scale,
        )
        .is_empty());
        assert!(paged_attention_decode(
            &f.q[..4],
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            3,
            f.scale,
        )
        .is_empty());
        assert!(paged_attention_prefill(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim, f.nh, f.nkv, 0, 0, f.scale,
        )
        .is_empty());
        assert!(paged_attention_prefill(
            &f.q, &f.k, &f.v, &f.table, 0, f.kv_dim, f.head_dim, f.nh, f.nkv, 1, 0, f.scale,
        )
        .is_empty());
        // No tokens available -> all-zero output of the right shape.
        let got = paged_attention_decode(
            &f.q,
            &f.k,
            &f.v,
            &[],
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            3,
            f.scale,
        );
        assert_eq!(got.len(), f.nh * f.head_dim);
        assert!(got.iter().all(|x| *x == 0.0));
    }
}
