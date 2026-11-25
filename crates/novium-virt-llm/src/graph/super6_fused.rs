//! Fused AVX2 Q6_K dequant-dot for the output head.
//!
//! Q6_K: 210 bytes per 256 values. Two 128-value sub-blocks, each with 4
//! value groups of 32 built from 4-bit low nibbles + 2-bit high bits,
//! producing 6-bit indices 0..63 into a LUT of signed i8 values [-32..31],
//! scaled by per-16-value i8 scales and one f16 block scale.
//!
//! The hot loop quantizes activations to i16 once per call, then uses
//! vpmaddwd for integer products and accumulates in SIMD f32 with the block
//! scales folded into each 16-value half — one horizontal sum per row.

use std::arch::x86_64::*;

const KV6: [i8; 64] = {
    let mut a = [0i8; 64];
    let mut i = 0;
    while i < 64 {
        a[i] = (i as i32 - 32) as i8;
        i += 1;
    }
    a
};

/// Look up 16 six-bit indices (0..63) in the LUT, returning 16 i8 values.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn lut16(idx: __m128i, luta: __m256i, lutb: __m256i) -> __m128i {
    let q = _mm_and_si128(idx, _mm_set1_epi8(0x0f));
    let quad = _mm_and_si128(_mm_srli_epi16(idx, 4), _mm_set1_epi8(0x03));
    let s0 = _mm_shuffle_epi8(_mm256_castsi256_si128(luta), q);
    let s1 = _mm_shuffle_epi8(_mm256_extracti128_si256(luta, 1), q);
    let s2 = _mm_shuffle_epi8(_mm256_castsi256_si128(lutb), q);
    let s3 = _mm_shuffle_epi8(_mm256_extracti128_si256(lutb, 1), q);
    let is1 = _mm_cmpeq_epi8(quad, _mm_set1_epi8(1));
    let is2 = _mm_cmpeq_epi8(quad, _mm_set1_epi8(2));
    let is3 = _mm_cmpeq_epi8(quad, _mm_set1_epi8(3));
    let v = _mm_blendv_epi8(s0, s1, is1);
    let v = _mm_blendv_epi8(v, s2, is2);
    _mm_blendv_epi8(v, s3, is3)
}

#[target_feature(enable = "avx2")]
unsafe fn super6_madd_matvec(
    x: &[f32],
    packed: &[u8],
    in_dim: usize,
    start: usize,
    end: usize,
) -> Vec<f32> {
    let luta = _mm256_loadu_si256(KV6[0..16].as_ptr() as *const __m256i);
    // Build 256-bit LUTs with each 16-entry quadrant duplicated across lanes.
    let mk16 = |a: usize| {
        _mm256_setr_epi8(
            KV6[a],
            KV6[a + 1],
            KV6[a + 2],
            KV6[a + 3],
            KV6[a + 4],
            KV6[a + 5],
            KV6[a + 6],
            KV6[a + 7],
            KV6[a + 8],
            KV6[a + 9],
            KV6[a + 10],
            KV6[a + 11],
            KV6[a + 12],
            KV6[a + 13],
            KV6[a + 14],
            KV6[a + 15],
            KV6[a],
            KV6[a + 1],
            KV6[a + 2],
            KV6[a + 3],
            KV6[a + 4],
            KV6[a + 5],
            KV6[a + 6],
            KV6[a + 7],
            KV6[a + 8],
            KV6[a + 9],
            KV6[a + 10],
            KV6[a + 11],
            KV6[a + 12],
            KV6[a + 13],
            KV6[a + 14],
            KV6[a + 15],
        )
    };
    let luta = mk16(0);
    let lutb = mk16(16);
    // lut16 needs quadrants 0..3. Pack q0,q1 into luta; q2,q3 into lutb.
    let luta = _mm256_setr_epi8(
        KV6[0], KV6[1], KV6[2], KV6[3], KV6[4], KV6[5], KV6[6], KV6[7], KV6[8], KV6[9], KV6[10],
        KV6[11], KV6[12], KV6[13], KV6[14], KV6[15], KV6[16], KV6[17], KV6[18], KV6[19], KV6[20],
        KV6[21], KV6[22], KV6[23], KV6[24], KV6[25], KV6[26], KV6[27], KV6[28], KV6[29], KV6[30],
        KV6[31],
    );
    let lutb = _mm256_setr_epi8(
        KV6[32], KV6[33], KV6[34], KV6[35], KV6[36], KV6[37], KV6[38], KV6[39], KV6[40], KV6[41],
        KV6[42], KV6[43], KV6[44], KV6[45], KV6[46], KV6[47], KV6[48], KV6[49], KV6[50], KV6[51],
        KV6[52], KV6[53], KV6[54], KV6[55], KV6[56], KV6[57], KV6[58], KV6[59], KV6[60], KV6[61],
        KV6[62], KV6[63],
    );

    let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let xs = if amax > 0.0 { 32767.0 / amax } else { 1.0 };
    let inv = 1.0 / xs;
    let xi: Vec<i16> = x
        .iter()
        .map(|&v| (v * xs).round().clamp(-32767.0, 32767.0) as i16)
        .collect();
    let mask0f = _mm_set1_epi8(0x0f);
    let mask03 = _mm_set1_epi8(0x03);
    let row_bytes = in_dim / 256 * 210;
    let mut out = vec![0.0f32; end - start];
    for r in start..end {
        let rowp = packed.as_ptr().add(r * row_bytes);
        if r * row_bytes + row_bytes > packed.len() {
            break;
        }
        // SIMD accumulator — one horizontal sum per row instead of 16 scalar.
        let mut vacc = _mm256_setzero_ps();
        let mut p = 0usize;
        let mut j = 0usize;
        while p + 210 <= row_bytes && j + 256 <= in_dim {
            let bscale = crate::model::quant::f16_to_f32(u16::from_le_bytes([
                *rowp.add(p + 208),
                *rowp.add(p + 209),
            ]));
            for sub in 0..2 {
                let ql = p + sub * 64;
                let qh = p + 128 + sub * 32;
                let sc = p + 192 + sub * 8;
                for g in 0..4 {
                    let base = j + sub * 128 + g * 32;
                    let qlb = ql + (g % 2) * 32;
                    let shift = (g / 2) * 4;
                    let hishift = (g % 4) * 2;
                    for half in 0..2 {
                        let off = half * 16;
                        let lb = _mm_loadu_si128(rowp.add(qlb + off) as *const __m128i);
                        let hb = _mm_loadu_si128(rowp.add(qh + off) as *const __m128i);
                        let nib = if shift == 0 {
                            _mm_and_si128(lb, mask0f)
                        } else {
                            _mm_and_si128(_mm_srli_epi16(lb, 4), mask0f)
                        };
                        let hv = match hishift {
                            0 => _mm_and_si128(hb, mask03),
                            2 => _mm_and_si128(_mm_srli_epi16(hb, 2), mask03),
                            4 => _mm_and_si128(_mm_srli_epi16(hb, 4), mask03),
                            _ => _mm_and_si128(_mm_srli_epi16(hb, 6), mask03),
                        };
                        let idx = _mm_or_si128(nib, _mm_slli_epi16(hv, 4));
                        // Q6_K codebook is linear: value = index - 32. No LUT.
                        let kvlo =
                            _mm256_sub_epi16(_mm256_cvtepu8_epi16(idx), _mm256_set1_epi16(32));
                        let xv = _mm256_loadu_si256(xi.as_ptr().add(base + off) as *const __m256i);
                        let prod_i = _mm256_madd_epi16(kvlo, xv);
                        let prod_f = _mm256_cvtepi32_ps(prod_i);
                        let s = *rowp.add(sc + g * 2 + half) as i8 as f32;
                        let scaled = _mm256_mul_ps(prod_f, _mm256_set1_ps(s * bscale));
                        vacc = _mm256_add_ps(vacc, scaled);
                    }
                }
            }
            p += 210;
            j += 256;
        }
        let mut b = [0.0f32; 8];
        _mm256_storeu_ps(b.as_mut_ptr(), vacc);
        out[r - start] = (b.iter().sum::<f32>()) * inv;
    }
    out
}

/// Fused Q6_K matvec with row sharding across 6 CPU workers.
pub fn super6_fused_matvec(x: &[f32], packed: &[u8], in_dim: usize, out_dim: usize) -> Vec<f32> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(6)
        .min(out_dim.max(1));
    if threads <= 1 {
        return super6_chunk(x, packed, in_dim, 0, out_dim);
    }
    let mut out = vec![0.0f32; out_dim];
    let chunk = (out_dim + threads - 1) / threads;
    let out_ptr = out.as_mut_ptr();
    let pack_ptr = packed.as_ptr();
    let x_ptr = x.as_ptr();
    let pack_len = packed.len();
    let mut jobs = Vec::with_capacity(threads);
    for t in 0..threads {
        let start = t * chunk;
        let end = (start + chunk).min(out_dim);
        if start >= end {
            break;
        }
        let op = novium_virt_kernels::parallel::SendPtr::new(unsafe { out_ptr.add(start) });
        let pp = novium_virt_kernels::parallel::SendConstPtr::new(pack_ptr);
        let xp = novium_virt_kernels::parallel::SendConstPtr::new(x_ptr);
        jobs.push(move || {
            let dst = unsafe { std::slice::from_raw_parts_mut(op.get(), end - start) };
            let pk = unsafe { std::slice::from_raw_parts(pp.get(), pack_len) };
            let xv = unsafe { std::slice::from_raw_parts(xp.get(), in_dim) };
            let part = super6_chunk(xv, pk, in_dim, start, end);
            dst.copy_from_slice(&part);
        });
    }
    novium_virt_kernels::parallel::parallel_run(threads, 0, jobs);
    out
}

fn super6_chunk(x: &[f32], packed: &[u8], in_dim: usize, start: usize, end: usize) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                return super6_madd_matvec(x, packed, in_dim, start, end);
            }
        }
    }
    let row_bytes = in_dim / 256 * 210;
    (start..end)
        .map(|r| {
            let s = r * row_bytes;
            let e = (s + row_bytes).min(packed.len());
            super6_scalar(x, &packed[s..e], in_dim)
        })
        .collect()
}

fn super6_scalar(x: &[f32], packed: &[u8], n: usize) -> f32 {
    let mut p = 0usize;
    let mut j = 0usize;
    let mut total = 0.0f32;
    while p + 210 <= packed.len() && j + 256 <= n {
        let scale =
            crate::model::quant::f16_to_f32(u16::from_le_bytes([packed[p + 208], packed[p + 209]]));
        let mut ql = p;
        let mut qh = p + 128;
        let mut sc = p + 192;
        for _ in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((packed[ql + l] & 0x0f) as u32) | (((packed[qh + l] & 3) as u32) << 4))
                    as i32
                    - 32;
                let q2 = (((packed[ql + l + 32] & 0x0f) as u32)
                    | ((((packed[qh + l] >> 2) & 3) as u32) << 4)) as i32
                    - 32;
                let q3 = (((packed[ql + l] >> 4) as u32)
                    | ((((packed[qh + l] >> 4) & 3) as u32) << 4)) as i32
                    - 32;
                let q4 = (((packed[ql + l + 32] >> 4) as u32)
                    | ((((packed[qh + l] >> 6) & 3) as u32) << 4)) as i32
                    - 32;
                total += x[j + l] * scale * (packed[sc + is] as i8) as f32 * q1 as f32;
                total += x[j + l + 32] * scale * (packed[sc + is + 2] as i8) as f32 * q2 as f32;
                total += x[j + l + 64] * scale * (packed[sc + is + 4] as i8) as f32 * q3 as f32;
                total += x[j + l + 96] * scale * (packed[sc + is + 6] as i8) as f32 * q4 as f32;
            }
            j += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        p += 210;
    }
    total
}

/// Public fused Q6_K dot (single row, reference).
pub fn super6_fused_dot(x: &[f32], packed: &[u8], n: usize) -> f32 {
    super6_scalar(x, packed, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_row(x: &[f32], row: &[u8], n: usize) -> Vec<f32> {
        // Use the scalar reference for each output row to compare matvec.
        let mut out = vec![0.0f32; n / 256];
        for (r, o) in out.iter_mut().enumerate() {
            let s = r * 210;
            let e = (s + 210).min(row.len());
            *o = super6_scalar(x, &row[s..e], n);
        }
        out
    }

    #[test]
    fn q6k_fused_matvec_matches_reference() {
        let in_dim = 256usize;
        let out_dim = 4usize;
        let mut packed = vec![0u8; in_dim / 256 * 210 * out_dim];
        for (i, b) in packed.iter_mut().enumerate() {
            *b = ((i * 7 + 3) % 256) as u8;
        }
        // f16 scale 1.0 at each block offset.
        for r in 0..out_dim {
            let o = r * 210 + 208;
            packed[o] = 0x00;
            packed[o + 1] = 0x3C;
        }
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.1)
            .collect();
        let got = super6_fused_matvec(&x, &packed, in_dim, out_dim);
        let exp = reference_row(&x, &packed, in_dim);
        for (a, e) in got.iter().zip(&exp) {
            assert!(
                (a - e).abs() <= 5e-3 * (1.0 + e.abs()),
                "got {a}, expected {e}"
            );
        }
    }
}
