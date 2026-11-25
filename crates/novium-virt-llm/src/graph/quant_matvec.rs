//! Dequantize-and-accumulate matvec over GGUF packed weights.

use crate::model::gguf::GgufTensorType;
use crate::model::quant::{
    e8m0_to_f32_half, f16_to_f32, fp8_e4m3_to_f32, ue4m3_to_f32, CODEBOOK_FLOAT4,
};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn supports_fast_path(t: GgufTensorType) -> bool {
    matches!(
        t,
        GgufTensorType::F32
            | GgufTensorType::F16
            | GgufTensorType::Bf16
            | GgufTensorType::Q4_0
            | GgufTensorType::Q4_1
            | GgufTensorType::Q5_0
            | GgufTensorType::Q5_1
            | GgufTensorType::Q8_0
            | GgufTensorType::Q8_1
            | GgufTensorType::Q4K
            | GgufTensorType::Q5K
            | GgufTensorType::Q6K
            | GgufTensorType::MXFP4
            | GgufTensorType::NVFP4
            | GgufTensorType::F8E4M3
            | GgufTensorType::Q1_0
            | GgufTensorType::Q2_0
            | GgufTensorType::TQ1_0
            | GgufTensorType::TQ2_0
            | GgufTensorType::IQ4Nl
    )
}

pub fn quantized_matvec(
    input: &[f32],
    packed: &[u8],
    typ: GgufTensorType,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let zeros = || vec![0.0f32; out_dim];
    if !supports_fast_path(typ) || in_dim == 0 || out_dim == 0 {
        return zeros();
    }
    let total = match in_dim.checked_mul(out_dim) {
        Some(v) => v,
        None => return zeros(),
    };
    if input.len() < in_dim {
        return zeros();
    }
    let bs = typ.block_size();
    let bb = typ.bytes_per_block();
    let nb = total / bs + usize::from(total % bs != 0);
    match nb.checked_mul(bb) {
        Some(need) if packed.len() >= need => {}
        _ => return zeros(),
    }

    // Every type in `supports_fast_path` has a `dequant_block` arm, so the
    // format-generic AVX2/FMA path works for all of them. The old whitelist
    // (F32/Q8_0/Q4_0) left BF16, K-quants and IQ4_NL on a scalar path that
    // performed an integer division per element — the dominant decode cost.
    #[cfg(target_arch = "x86_64")]
    let use_avx =
        in_dim % bs == 0 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx = false;

    if use_avx {
        return unsafe { avx_matvec(input, packed, typ, in_dim, out_dim) };
    }
    scalar_matvec(input, packed, typ, in_dim, out_dim, total)
}

/// Row-sharded matvec for large projections (e.g. the 151936-way output head).
/// Output rows are independent, so each worker dequantizes/dots a disjoint row
/// range with the AVX2 kernel and writes straight into its own slice — no
/// reduction is needed. Falls back to the single-threaded path for small
/// matrices or layouts whose rows are not a whole number of quant blocks.
pub fn quantized_matvec_parallel(
    input: &[f32],
    packed: &[u8],
    typ: GgufTensorType,
    in_dim: usize,
    out_dim: usize,
    threads: usize,
    priority: i32,
) -> Vec<f32> {
    let bs = typ.block_size();
    if threads <= 1 || in_dim == 0 || out_dim == 0 || in_dim % bs != 0 {
        return quantized_matvec(input, packed, typ, in_dim, out_dim);
    }
    let bb = typ.bytes_per_block();
    let blocks_per_row = in_dim / bs;
    let row_bytes = blocks_per_row * bb;
    if packed.len() < out_dim * row_bytes {
        return quantized_matvec(input, packed, typ, in_dim, out_dim);
    }
    let mut out = vec![0.0f32; out_dim];
    let chunk = (out_dim + threads - 1) / threads;
    let out_ptr = out.as_mut_ptr();
    let packed_ptr = packed.as_ptr();
    let x_ptr = input.as_ptr();
    let mut jobs = Vec::with_capacity(threads);
    for t in 0..threads {
        let start = t * chunk;
        let end = (start + chunk).min(out_dim);
        if start >= end {
            break;
        }
        let rows = end - start;
        let out_p = novium_virt_kernels::parallel::SendPtr::new(unsafe { out_ptr.add(start) });
        let pack_p = novium_virt_kernels::parallel::SendConstPtr::new(unsafe {
            packed_ptr.add(start * row_bytes)
        });
        let x_p = novium_virt_kernels::parallel::SendConstPtr::new(x_ptr);
        let pack_len = rows * row_bytes;
        jobs.push(move || {
            // SAFETY: each worker owns a disjoint output range and packed rows.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_p.get(), rows) };
            let src = unsafe { std::slice::from_raw_parts(pack_p.get(), pack_len) };
            let x = unsafe { std::slice::from_raw_parts(x_p.get(), in_dim) };
            let values = quantized_matvec(x, src, typ, in_dim, rows);
            dst.copy_from_slice(&values);
        });
    }
    novium_virt_kernels::parallel::parallel_run(threads, priority, jobs);
    out
}

fn scalar_matvec(
    input: &[f32],
    packed: &[u8],
    typ: GgufTensorType,
    in_dim: usize,
    out_dim: usize,
    total: usize,
) -> Vec<f32> {
    let bs = typ.block_size();
    let bb = typ.bytes_per_block();
    let nb = total / bs + usize::from(total % bs != 0);
    let mut out = vec![0.0f32; out_dim];
    let mut buf = [0.0f32; 256];
    for b in 0..nb {
        dequant_block(typ, &packed[b * bb..(b + 1) * bb], &mut buf[..bs]);
        for k in 0..bs {
            let flat = b * bs + k;
            if flat >= total {
                break;
            }
            let i = flat / in_dim;
            let j = flat - i * in_dim;
            out[i] += input[j] * buf[k];
        }
    }
    out
}

/// Precomputed f16→f32 table: one indexed load replaces a branchy conversion
/// in the hot dequant loop (256 KB, built once).
static F16_TABLE: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    (0..=u16::MAX)
        .map(crate::model::quant::f16_to_f32)
        .collect()
});
#[inline]
fn f16_scale_table() -> &'static [f32] {
    &F16_TABLE
}

/// Fused AVX2 IQ4_NL dequant-dot: 18 packed bytes -> 32 f32 values multiplied
/// and accumulated in one pass, with no intermediate f32 row buffer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_nonlinear4_fused(x: &[f32], packed: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    // Constant LUT (compiler emits a static load, no per-row rebuild).
    let lut = _mm256_setr_epi8(
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113, -127, -104, -83,
        -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    );
    let mask0f = _mm_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_ps();
    let mut p = 0usize;
    let mut j = 0usize;
    while j + 32 <= n && p + 18 <= packed.len() {
        let scale = f16_scale_table()[u16::from_le_bytes([packed[p], packed[p + 1]]) as usize];
        let nib = _mm_loadu_si128(packed.as_ptr().add(p + 2) as *const __m128i);
        let lo = _mm_and_si128(nib, mask0f);
        let hi = _mm_and_si128(_mm_srli_epi16(nib, 4), mask0f);
        let idx = _mm256_set_m128i(hi, lo);
        let vals = _mm256_shuffle_epi8(lut, idx);
        let lo128 = _mm256_castsi256_si128(vals);
        let hi128 = _mm256_extracti128_si256(vals, 1);
        // cvtepi8_epi32 converts only the low 8 bytes of each 128-bit lane;
        // 32 values need four conversions (8 bytes each).
        let qv = [
            _mm256_cvtepi8_epi32(lo128),
            _mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)),
            _mm256_cvtepi8_epi32(hi128),
            _mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)),
        ];
        let s = _mm256_set1_ps(scale);
        for k in 0..4 {
            let f = _mm256_cvtepi32_ps(qv[k]);
            acc = _mm256_fmadd_ps(
                _mm256_mul_ps(f, s),
                _mm256_loadu_ps(x.as_ptr().add(j + k * 8)),
                acc,
            );
        }
        p += 18;
        j += 32;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut total =
        ((buf[0] + buf[1]) + (buf[2] + buf[3])) + ((buf[4] + buf[5]) + (buf[6] + buf[7]));
    // scalar tail (should not trigger for the aligned dims used by GGUF)
    const KV_TAIL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    while j < n {
        let scale = f16_scale_table()[u16::from_le_bytes([packed[p], packed[p + 1]]) as usize];
        total += x[j]
            * scale
            * KV_TAIL[(packed[p + 2 + (j % 32) / 2] >> (4 * ((j % 32) % 2))) as usize & 0x0f]
                as f32;
        j += 1;
        if j % 32 == 0 {
            p += 18;
        }
    }
    total
}

/// IQ4_NL matvec with integer `vpmaddwd`: quantize activations to i16 once
/// per call (≈1/32767 precision), then each 32-value block needs only two
/// shuffles + two cvtepi8_epi16 + two madd_epi16 — no f32 conversions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_nonlinear4_madd(
    input: &[f32],
    packed: &[u8],
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    use std::arch::x86_64::*;
    let amax = input.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let xscale = if amax > 0.0 { 32767.0 / amax } else { 1.0 };
    let inv_xscale = 1.0 / xscale;
    let mut xi = vec![0i16; in_dim];
    for i in 0..in_dim {
        xi[i] = (input[i] * xscale).round().clamp(-32767.0, 32767.0) as i16;
    }

    let lut = _mm256_setr_epi8(
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113, -127, -104, -83,
        -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    );
    let mask0f = _mm_set1_epi8(0x0f);
    let row_bytes = in_dim / 32 * 18;
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let rowp = packed.as_ptr().add(r * row_bytes);
        // SIMD f32 accumulator: fold block scale into each 32-value group,
        // one horizontal sum per row instead of one per block.
        let mut vacc = _mm256_setzero_ps();
        let mut q = 0usize;
        let mut bp = 0usize;
        while q + 32 <= in_dim {
            let scale =
                f16_scale_table()[u16::from_le_bytes([*rowp.add(bp), *rowp.add(bp + 1)]) as usize];
            let nib = _mm_loadu_si128(rowp.add(bp + 2) as *const __m128i);
            let lo = _mm_and_si128(nib, mask0f);
            let hi = _mm_and_si128(_mm_srli_epi16(nib, 4), mask0f);
            let idx = _mm256_set_m128i(hi, lo);
            let vals = _mm256_shuffle_epi8(lut, idx);
            let klo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vals));
            let khi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vals, 1));
            let xlo = _mm256_loadu_si256(xi.as_ptr().add(q) as *const __m256i);
            let xhi = _mm256_loadu_si256(xi.as_ptr().add(q + 16) as *const __m256i);
            let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(klo, xlo));
            let p2 = _mm256_cvtepi32_ps(_mm256_madd_epi16(khi, xhi));
            let sv = _mm256_set1_ps(scale);
            vacc = _mm256_add_ps(
                vacc,
                _mm256_add_ps(_mm256_mul_ps(p1, sv), _mm256_mul_ps(p2, sv)),
            );
            q += 32;
            bp += 18;
        }
        let mut b = [0.0f32; 8];
        _mm256_storeu_ps(b.as_mut_ptr(), vacc);
        out[r] = b.iter().sum::<f32>() * inv_xscale;
    }
    out
}

unsafe fn avx_matvec(
    input: &[f32],
    packed: &[u8],
    typ: GgufTensorType,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let bs = typ.block_size();
    let bb = typ.bytes_per_block();
    let mut out = vec![0.0f32; out_dim];
    let mut row = vec![0.0f32; in_dim];
    let x = &input[..in_dim];
    // IQ4_NL: integer vpmaddwd path quantizes activations once per call.
    if typ == GgufTensorType::IQ4Nl && in_dim % 32 == 0 {
        return dot_nonlinear4_madd(input, packed, in_dim, out_dim);
    }
    // F16: many GGUF models store the output head in f16 even when the body is
    // quantized. Use the F16C-native dot (vptest + vfmadd) instead of the
    // per-element dequant_block path (~155M calls for a 151936-row head).
    if typ == GgufTensorType::F16 {
        let row_bytes = in_dim * 2;
        let mut f16row = vec![0u16; in_dim];
        for i in 0..out_dim {
            let start = i * row_bytes;
            if start + row_bytes > packed.len() {
                break;
            }
            for c in 0..in_dim {
                f16row[c] = u16::from_le_bytes([packed[start + c * 2], packed[start + c * 2 + 1]]);
            }
            out[i] = novium_virt_kernels::simd::dot_f16_native(x, &f16row);
        }
        return out;
    }
    for i in 0..out_dim {
        match typ {
            GgufTensorType::F32 => {
                for j in 0..in_dim {
                    let o = (i * in_dim + j) * 4;
                    row[j] = f32::from_le_bytes([
                        packed[o],
                        packed[o + 1],
                        packed[o + 2],
                        packed[o + 3],
                    ]);
                }
            }
            _ => {
                let bpr = in_dim / bs;
                for b in 0..bpr {
                    let blk = i * bpr + b;
                    let boff = blk * bb;
                    dequant_block(
                        typ,
                        &packed[boff..boff + bb],
                        &mut row[b * bs..(b + 1) * bs],
                    );
                }
            }
        }
        out[i] = dot_avx(x, &row);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 8)),
            _mm256_loadu_ps(b.as_ptr().add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 16)),
            _mm256_loadu_ps(b.as_ptr().add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 24)),
            _mm256_loadu_ps(b.as_ptr().add(i + 24)),
            acc3,
        );
        i += 32;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc0,
        );
        i += 8;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut t = [0.0f32; 8];
    _mm256_storeu_ps(t.as_mut_ptr(), acc0);
    let mut s = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

// ---- per-block dequantizers (mirror model::quant, on the stack) ----

#[inline]
fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

#[inline]
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn unpack_super_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_block(typ: GgufTensorType, b: &[u8], d: &mut [f32]) {
    match typ {
        GgufTensorType::F32 => {
            d[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        GgufTensorType::F16 => {
            d[0] = f16_to_f32(u16_at(b, 0));
        }
        GgufTensorType::Bf16 => {
            d[0] = f32::from_bits((u16_at(b, 0) as u32) << 16);
        }
        GgufTensorType::Q4_0 => {
            let scale = f16_to_f32(u16_at(b, 0));
            for j in 0..16 {
                let q = b[2 + j];
                d[j] = ((q & 0x0f) as i32 - 8) as f32 * scale;
                d[j + 16] = ((q >> 4) as i32 - 8) as f32 * scale;
            }
        }
        GgufTensorType::Q4_1 => {
            let scale = f16_to_f32(u16_at(b, 0));
            let min = f16_to_f32(u16_at(b, 2));
            for j in 0..16 {
                let q = b[4 + j];
                d[j] = (q & 0x0f) as f32 * scale + min;
                d[j + 16] = (q >> 4) as f32 * scale + min;
            }
        }
        GgufTensorType::Q5_0 => {
            let scale = f16_to_f32(u16_at(b, 0));
            let qh = u32_at(b, 2);
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let q = b[6 + j];
                let x0 = (((q & 0x0f) as u32) | xh0) as i32 - 16;
                let x1 = (((q >> 4) as u32) | xh1) as i32 - 16;
                d[j] = x0 as f32 * scale;
                d[j + 16] = x1 as f32 * scale;
            }
        }
        GgufTensorType::Q5_1 => {
            let scale = f16_to_f32(u16_at(b, 0));
            let min = f16_to_f32(u16_at(b, 2));
            let qh = u32_at(b, 4);
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let q = b[8 + j];
                let x0 = (q & 0x0f) as u32 | xh0;
                let x1 = (q >> 4) as u32 | xh1;
                d[j] = x0 as f32 * scale + min;
                d[j + 16] = x1 as f32 * scale + min;
            }
        }
        GgufTensorType::Q8_0 => {
            let scale = f16_to_f32(u16_at(b, 0));
            for j in 0..32 {
                d[j] = (b[2 + j] as i8) as f32 * scale;
            }
        }
        GgufTensorType::Q8_1 => {
            let scale = f16_to_f32(u16_at(b, 0));
            for j in 0..32 {
                d[j] = (b[4 + j] as i8) as f32 * scale;
            }
        }
        GgufTensorType::Q4K => {
            let scale = f16_to_f32(u16_at(b, 0));
            let dmin = f16_to_f32(u16_at(b, 2));
            let scales = &b[4..16];
            let mut q = 16usize;
            let mut di = 0usize;
            let mut is = 0usize;
            for _ in 0..4 {
                let (s1, m1) = unpack_super_scale_min(is, scales);
                let (s2, m2) = unpack_super_scale_min(is + 1, scales);
                let d1 = scale * s1 as f32;
                let mm1 = dmin * m1 as f32;
                let d2 = scale * s2 as f32;
                let mm2 = dmin * m2 as f32;
                for l in 0..32 {
                    d[di] = d1 * (b[q + l] & 0x0f) as f32 - mm1;
                    di += 1;
                }
                for l in 0..32 {
                    d[di] = d2 * (b[q + l] >> 4) as f32 - mm2;
                    di += 1;
                }
                q += 32;
                is += 2;
            }
        }
        GgufTensorType::Q5K => {
            let scale = f16_to_f32(u16_at(b, 0));
            let dmin = f16_to_f32(u16_at(b, 2));
            let scales = &b[4..16];
            let mut ql = 48usize;
            let mut di = 0usize;
            let mut is = 0usize;
            let mut u1 = 1u8;
            let mut u2 = 2u8;
            for _ in 0..4 {
                let (s1, m1) = unpack_super_scale_min(is, scales);
                let (s2, m2) = unpack_super_scale_min(is + 1, scales);
                let d1 = scale * s1 as f32;
                let mm1 = dmin * m1 as f32;
                let d2 = scale * s2 as f32;
                let mm2 = dmin * m2 as f32;
                for l in 0..32 {
                    let q = b[ql + l];
                    let h = b[16 + l];
                    let lo = (q & 0x0f) as f32 + if h & u1 != 0 { 16.0 } else { 0.0 };
                    let hi = (q >> 4) as f32 + if h & u2 != 0 { 16.0 } else { 0.0 };
                    d[di] = d1 * lo - mm1;
                    d[di + 32] = d2 * hi - mm2;
                    di += 1;
                }
                di += 32;
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        GgufTensorType::Q6K => {
            let scale = f16_to_f32(u16_at(b, 208));
            let mut ql = 0usize;
            let mut qh = 128usize;
            let mut sc = 192usize;
            let mut di = 0usize;
            for _ in 0..2 {
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((b[ql + l] & 0x0f) as u32) | (((b[qh + l] >> 0) as u32 & 3) << 4))
                        as i32
                        - 32;
                    let q2 = (((b[ql + l + 32] & 0x0f) as u32)
                        | (((b[qh + l] >> 2) as u32 & 3) << 4)) as i32
                        - 32;
                    let q3 = (((b[ql + l] >> 4) as u32) | (((b[qh + l] >> 4) as u32 & 3) << 4))
                        as i32
                        - 32;
                    let q4 = (((b[ql + l + 32] >> 4) as u32) | (((b[qh + l] >> 6) as u32 & 3) << 4))
                        as i32
                        - 32;
                    let s0 = (b[sc + is] as i8) as f32;
                    let s2 = (b[sc + is + 2] as i8) as f32;
                    let s4 = (b[sc + is + 4] as i8) as f32;
                    let s6 = (b[sc + is + 6] as i8) as f32;
                    d[di + l] = scale * s0 * q1 as f32;
                    d[di + l + 32] = scale * s2 * q2 as f32;
                    d[di + l + 64] = scale * s4 * q3 as f32;
                    d[di + l + 96] = scale * s6 * q4 as f32;
                }
                di += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        GgufTensorType::MXFP4 => {
            let scale = e8m0_to_f32_half(b[0]);
            for j in 0..16 {
                d[j] = CODEBOOK_FLOAT4[(b[1 + j] & 0x0f) as usize] as f32 * scale;
                d[j + 16] = CODEBOOK_FLOAT4[(b[1 + j] >> 4) as usize] as f32 * scale;
            }
        }
        GgufTensorType::NVFP4 => {
            for s in 0..4 {
                let scale = ue4m3_to_f32(b[s]);
                for j in 0..8 {
                    let q = b[4 + s * 8 + j];
                    d[s * 16 + j] = CODEBOOK_FLOAT4[(q & 0x0f) as usize] as f32 * scale;
                    d[s * 16 + 8 + j] = CODEBOOK_FLOAT4[(q >> 4) as usize] as f32 * scale;
                }
            }
        }
        GgufTensorType::F8E4M3 => {
            d[0] = fp8_e4m3_to_f32(b[0]);
        }
        GgufTensorType::Q1_0 => {
            let scale = f16_to_f32(u16_at(b, 0));
            for j in 0..128 {
                let bit = (b[2 + j / 8] >> (j % 8)) & 1;
                d[j] = if bit != 0 { scale } else { -scale };
            }
        }
        GgufTensorType::Q2_0 => {
            let scale = f16_to_f32(u16_at(b, 0));
            for j in 0..64 {
                let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 0x03;
                d[j] = (q as i32 - 1) as f32 * scale;
            }
        }
        GgufTensorType::TQ1_0 => {
            const POW3: [u16; 5] = [1, 3, 9, 27, 81];
            let scale = f16_to_f32(u16_at(b, 52));
            let mut o = 0;
            for (base, len) in [(0usize, 32usize), (32, 16)] {
                for &p in &POW3 {
                    for m in 0..len {
                        let q = b[base + m] as u16 * p;
                        d[o] = ((((q * 3) >> 8) as i32) - 1) as f32 * scale;
                        o += 1;
                    }
                }
            }
            for &p in &POW3[..4] {
                for j in 0..4 {
                    let q = b[48 + j] as u16 * p;
                    d[o] = ((((q * 3) >> 8) as i32) - 1) as f32 * scale;
                    o += 1;
                }
            }
        }
        GgufTensorType::TQ2_0 => {
            let scale = f16_to_f32(u16_at(b, 64));
            for (j, chunk) in b[..64].chunks_exact(32).enumerate() {
                for l in 0..4 {
                    for m in 0..32 {
                        let q = ((chunk[m] >> (l * 2)) & 3) as i32;
                        d[j * 128 + l * 32 + m] = (q - 1) as f32 * scale;
                    }
                }
            }
        }
        GgufTensorType::IQ4Nl => {
            const KVALUES: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            let scale = f16_to_f32(u16_at(b, 0));
            for j in 0..16 {
                let q = b[2 + j];
                d[j] = scale * KVALUES[(q & 0x0f) as usize] as f32;
                d[j + 16] = scale * KVALUES[(q >> 4) as usize] as f32;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::attention::matvec;
    use crate::model::quant::dequantize;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 24) as u8
        }
    }

    fn reference(
        input: &[f32],
        packed: &[u8],
        typ: GgufTensorType,
        in_dim: usize,
        out_dim: usize,
    ) -> Vec<f32> {
        let dq = dequantize(typ, packed, in_dim * out_dim).unwrap();
        matvec(input, &dq, in_dim, out_dim)
    }

    fn assert_close(got: &[f32], exp: &[f32]) {
        assert_eq!(got.len(), exp.len());
        for (a, e) in got.iter().zip(exp.iter()) {
            assert!(
                (a - e).abs() <= 1e-4 * (1.0 + e.abs()),
                "got {a}, expected {e}"
            );
        }
    }

    #[test]
    fn test_supports_fast_path() {
        for t in [
            GgufTensorType::F32,
            GgufTensorType::F16,
            GgufTensorType::Bf16,
            GgufTensorType::Q4_0,
            GgufTensorType::Q4_1,
            GgufTensorType::Q5_0,
            GgufTensorType::Q5_1,
            GgufTensorType::Q8_0,
            GgufTensorType::Q8_1,
            GgufTensorType::Q4K,
            GgufTensorType::Q5K,
            GgufTensorType::Q6K,
            GgufTensorType::MXFP4,
            GgufTensorType::NVFP4,
            GgufTensorType::F8E4M3,
            GgufTensorType::Q1_0,
            GgufTensorType::Q2_0,
            GgufTensorType::TQ1_0,
            GgufTensorType::TQ2_0,
        ] {
            assert!(supports_fast_path(t), "{t:?}");
        }
        for t in [
            GgufTensorType::Q4_2,
            GgufTensorType::Q2K,
            GgufTensorType::Q3K,
            GgufTensorType::Q8K,
            GgufTensorType::IQ2Xxs,
            GgufTensorType::F64,
        ] {
            assert!(!supports_fast_path(t), "{t:?}");
        }
    }

    fn packed_q4_0(nb: usize) -> Vec<u8> {
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        let mut v = Vec::new();
        for _ in 0..nb {
            v.extend_from_slice(&0x3800u16.to_le_bytes());
            for _ in 0..16 {
                v.push(rng.next());
            }
        }
        v
    }

    fn packed_q8_0(nb: usize) -> Vec<u8> {
        let mut rng = Lcg(0x0bad_c0de_00ff_00ff);
        let mut v = Vec::new();
        for _ in 0..nb {
            v.extend_from_slice(&0x3800u16.to_le_bytes());
            for _ in 0..32 {
                v.push(rng.next());
            }
        }
        v
    }

    fn packed_q4_k(nb: usize) -> Vec<u8> {
        let mut rng = Lcg(0xfeed_face_cafe_beef);
        let mut v = Vec::new();
        for _ in 0..nb {
            v.extend_from_slice(&0x3000u16.to_le_bytes());
            v.extend_from_slice(&0x3000u16.to_le_bytes());
            for _ in 0..140 {
                v.push(rng.next());
            }
        }
        v
    }

    fn packed_f16(n: usize) -> Vec<u8> {
        let mut rng = Lcg(0xdead_beef_1234_5678);
        let mut v = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let sign = (rng.next() & 1) as u16;
            let exp = 12u16 + (rng.next() % 6) as u16;
            let mant = (rng.next() as u16) & 0x3ff;
            v.extend_from_slice(&((sign << 15) | (exp << 10) | mant).to_le_bytes());
        }
        v
    }

    fn packed_mxfp4(nb: usize) -> Vec<u8> {
        let mut rng = Lcg(0x5eed_1234_5678_9abc);
        let mut v = Vec::with_capacity(nb * 17);
        for _ in 0..nb {
            v.push(127);
            for _ in 0..16 {
                v.push(rng.next());
            }
        }
        v
    }

    fn packed_nvfp4(nb: usize) -> Vec<u8> {
        let mut rng = Lcg(0x5eed_8765_4321_0fed);
        let mut v = Vec::with_capacity(nb * 36);
        for _ in 0..nb {
            for _ in 0..4 {
                v.push(0x38);
            }
            for _ in 0..32 {
                v.push(rng.next());
            }
        }
        v
    }

    fn packed_f8_e4m3(n: usize) -> Vec<u8> {
        let mut rng = Lcg(0x5eed_0f1e_2d3c_4b5a);
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let exp = rng.next() % 15;
            let man = rng.next() & 0x07;
            let sign = (rng.next() & 1) << 7;
            v.push(sign | (exp << 3) | man);
        }
        v
    }

    fn signal(in_dim: usize) -> Vec<f32> {
        (0..in_dim)
            .map(|j| ((j as f32 * 0.37).sin() * 0.5).max(-0.5))
            .collect()
    }

    fn check(typ: GgufTensorType, packed: &[u8], in_dim: usize, out_dim: usize) {
        let x = signal(in_dim);
        let got = quantized_matvec(&x, packed, typ, in_dim, out_dim);
        let exp = reference(&x, packed, typ, in_dim, out_dim);
        assert_close(&got, &exp);
    }

    #[test]
    fn test_q4_0_matches_reference() {
        let (i, o) = (64, 8);
        check(GgufTensorType::Q4_0, &packed_q4_0(i * o / 32), i, o);
    }

    #[test]
    fn test_q8_0_matches_reference() {
        let (i, o) = (64, 8);
        check(GgufTensorType::Q8_0, &packed_q8_0(i * o / 32), i, o);
    }

    /// Build valid IQ4_NL blocks: f16 scale (0.25) + 16 nibble bytes/32 values.
    fn packed_iq4_nl(blocks: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(blocks * 18);
        let mut rng = Lcg(0xdead_beef_1234_5678);
        for _ in 0..blocks {
            v.extend_from_slice(&crate::model::quant::f32_to_f16(0.25).to_le_bytes());
            for _ in 0..16 {
                v.push(rng.next());
            }
        }
        v
    }

    #[test]
    fn test_iq4_nl_fused_matches_reference() {
        // 1024 in_dim (multiple of 32) exercises all four 8-byte conversions
        // per 32-value block — the bug that previously dropped half the values.
        // The madd path quantizes activations to i16 (~1/32767 precision), so
        // use a 5e-4 tolerance instead of the default 1e-4.
        let (i, o) = (1024, 16);
        let packed = packed_iq4_nl(i * o / 32);
        let input: Vec<f32> = (0..i).map(|k| ((k % 19) as f32 - 9.0) * 0.1).collect();
        let got = quantized_matvec(&input, &packed, GgufTensorType::IQ4Nl, i, o);
        let exp = reference(&input, &packed, GgufTensorType::IQ4Nl, i, o);
        for (a, e) in got.iter().zip(&exp) {
            assert!(
                (a - e).abs() <= 5e-4 * (1.0 + e.abs()),
                "got {a}, expected {e}"
            );
        }
    }

    #[test]
    fn test_q4_k_matches_reference() {
        let (i, o) = (256, 4);
        check(GgufTensorType::Q4K, &packed_q4_k(i * o / 256), i, o);
    }

    #[test]
    fn test_f16_matches_reference() {
        let (i, o) = (63, 5);
        check(GgufTensorType::F16, &packed_f16(i * o), i, o);
    }

    #[test]
    fn test_mxfp4_matches_reference() {
        let (i, o) = (64, 8);
        check(GgufTensorType::MXFP4, &packed_mxfp4(i * o / 32), i, o);
    }

    #[test]
    fn test_nvfp4_matches_reference() {
        let (i, o) = (64, 8);
        check(GgufTensorType::NVFP4, &packed_nvfp4(i * o / 64), i, o);
    }

    #[test]
    fn test_f8_e4m3_matches_reference() {
        let (i, o) = (63, 5);
        check(GgufTensorType::F8E4M3, &packed_f8_e4m3(i * o), i, o);
    }

    #[test]
    fn test_non_aligned_in_dim() {
        let (i, o) = (40, 3);
        check(GgufTensorType::Q4_0, &packed_q4_0((i * o + 31) / 32), i, o);
    }

    #[test]
    fn test_guards() {
        let p = packed_q4_0(1);
        assert!(
            quantized_matvec(&[0.0; 32], &p, GgufTensorType::Q4_2, 32, 1)
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(quantized_matvec(&[1.0; 4], &p, GgufTensorType::Q4_0, 32, 1)
            .iter()
            .all(|&v| v == 0.0));
        assert!(
            quantized_matvec(&[1.0; 32], &[0u8; 3], GgufTensorType::Q4_0, 32, 1)
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(quantized_matvec(&[1.0; 32], &p, GgufTensorType::Q4_0, 32, 0).is_empty());
        assert!(
            quantized_matvec(&[1.0], &p, GgufTensorType::Q4_0, usize::MAX, 2)
                .iter()
                .all(|&v| v == 0.0)
        );
    }
}
