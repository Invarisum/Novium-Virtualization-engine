//! Fused AVX2 Q6_K dequant-dot for the output head.
//!
//! Q6_K: 210 bytes per 256 values. Two 128-value sub-blocks, each with 4
//! value groups of 32 built from 4-bit low nibbles + 2-bit high bits,
//! producing 6-bit indices 0..63 into a LUT of signed i8 values [-32..31],
//! scaled by per-16-value i8 scales and one f16 block scale.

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
#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q6k_dot_avx2(x: &[f32], packed: &[u8], n: usize) -> f32 {
    // LUT split into two 256-bit registers: luta = [kv0..15, kv16..31],
    // lutb = [kv32..47, kv48..63].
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
    // Quantize x to i16 once (1/32767 precision).
    let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let xs = if amax > 0.0 { 32767.0 / amax } else { 1.0 };
    let inv = 1.0 / xs;
    let xi: Vec<i16> = x
        .iter()
        .map(|&v| (v * xs).round().clamp(-32767.0, 32767.0) as i16)
        .collect();

    let mask0f = _mm_set1_epi8(0x0f);
    let mask03 = _mm_set1_epi8(0x03);
    let mut total = 0.0f32;
    let mut p = 0usize;
    let mut j = 0usize;
    while p + 210 <= packed.len() && j + 256 <= n {
        let scale =
            crate::model::quant::f16_to_f32(u16::from_le_bytes([packed[p + 208], packed[p + 209]]));
        for sub in 0..2 {
            let ql = p + sub * 64;
            let qh = p + 128 + sub * 32;
            let sc = p + 192 + sub * 8;
            // Four 32-value groups. Each group: 16 lo-nibble values from ql[a..a+16]
            // and 16 hi-nibble values from the same bytes; high 2 bits from qh.
            for g in 0..4 {
                let base = j + sub * 128 + g * 32;
                let qlb = ql + (g % 2) * 32;
                let shift = if g < 2 { 0 } else { 4 };
                let hishift = (g % 4) * 2;
                let mut gp0 = 0.0f32;
                let mut gp1 = 0.0f32;
                for half in 0..2 {
                    let off = half * 16;
                    let lb = _mm_loadu_si128(packed.as_ptr().add(qlb + off) as *const __m128i);
                    let hb = _mm_loadu_si128(packed.as_ptr().add(qh + off) as *const __m128i);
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
                    let kv = lut16(idx, luta, lutb);
                    let kvlo = _mm256_cvtepi8_epi16(kv);
                    let xv = _mm256_loadu_si256(xi.as_ptr().add(base + off) as *const __m256i);
                    let prod = _mm256_madd_epi16(kvlo, xv);
                    let mut b = [0i32; 8];
                    _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, prod);
                    let s: i32 = b.iter().sum();
                    if half == 0 {
                        gp0 = s as f32;
                    } else {
                        gp1 = s as f32;
                    }
                }
                // Group g uses sc[g*2] for values 0..15 and sc[g*2+1] for 16..31.
                let s0 = packed[sc + g * 2] as i8 as f32;
                let s1 = packed[sc + g * 2 + 1] as i8 as f32;
                total += (gp0 * s0 + gp1 * s1) * scale;
            }
        }
        p += 210;
        j += 256;
    }
    total * inv
}

/// Fused Q6_K matvec: all rows in one call with LUT setup hoisted out.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q6k_madd_matvec(x: &[f32], packed: &[u8], in_dim: usize, out_dim: usize) -> Vec<f32> {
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
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let rowp = packed.as_ptr().add(r * row_bytes);
        if r * row_bytes + row_bytes > packed.len() {
            break;
        }
        let mut total = 0.0f32;
        let mut p = 0usize;
        let mut j = 0usize;
        while p + 210 <= row_bytes && j + 256 <= in_dim {
            let scale = crate::model::quant::f16_to_f32(u16::from_le_bytes([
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
                    let mut gp0 = 0.0f32;
                    let mut gp1 = 0.0f32;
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
                        let kv = lut16(idx, luta, lutb);
                        let kvlo = _mm256_cvtepi8_epi16(kv);
                        let xv = _mm256_loadu_si256(xi.as_ptr().add(base + off) as *const __m256i);
                        let prod = _mm256_madd_epi16(kvlo, xv);
                        let mut b = [0i32; 8];
                        _mm256_storeu_si256(b.as_mut_ptr() as *mut __m256i, prod);
                        let s: i32 = b.iter().sum();
                        if half == 0 {
                            gp0 = s as f32;
                        } else {
                            gp1 = s as f32;
                        }
                    }
                    let s0 = *rowp.add(sc + g * 2) as i8 as f32;
                    let s1 = *rowp.add(sc + g * 2 + 1) as i8 as f32;
                    total += (gp0 * s0 + gp1 * s1) * scale;
                }
            }
            p += 210;
            j += 256;
        }
        out[r] = total * inv;
    }
    out
}

/// Public fused Q6_K matvec (all rows, hoisted setup).
pub fn q6k_fused_matvec(x: &[f32], packed: &[u8], in_dim: usize, out_dim: usize) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                return q6k_madd_matvec(x, packed, in_dim, out_dim);
            }
        }
    }
    // Scalar fallback: dequant each row via reference, then dot.
    let row_bytes = in_dim / 256 * 210;
    (0..out_dim)
        .map(|r| {
            let s = r * row_bytes;
            let e = (s + row_bytes).min(packed.len());
            q6k_scalar(x, &packed[s..e], in_dim)
        })
        .collect()
}

/// Public fused Q6_K dot with scalar reference fallback.
pub fn q6k_fused_dot(x: &[f32], packed: &[u8], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                return q6k_dot_avx2(x, packed, n);
            }
        }
    }
    q6k_scalar(x, packed, n)
}

fn q6k_scalar(x: &[f32], packed: &[u8], n: usize) -> f32 {
    let mut row = vec![0.0f32; n];
    let mut p = 0usize;
    let mut j = 0usize;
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
                row[j + l] = scale * (packed[sc + is] as i8) as f32 * q1 as f32;
                row[j + l + 32] = scale * (packed[sc + is + 2] as i8) as f32 * q2 as f32;
                row[j + l + 64] = scale * (packed[sc + is + 4] as i8) as f32 * q3 as f32;
                row[j + l + 96] = scale * (packed[sc + is + 6] as i8) as f32 * q4 as f32;
            }
            j += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        p += 210;
    }
    x.iter().zip(row.iter()).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6k_fused_matches_reference() {
        let n = 256usize;
        let mut packed = vec![0u8; 210];
        packed[208] = 0x00;
        packed[209] = 0x3C; // scale 1.0
        for i in 0..208 {
            packed[i] = ((i * 7 + 3) % 256) as u8;
        }
        let x: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
        let want = q6k_scalar(&x, &packed, n);
        let got = q6k_fused_dot(&x, &packed, n);
        let err = (got - want).abs();
        assert!(
            err <= want.abs() * 0.01 + 0.5,
            "got={got} want={want} err={err}"
        );
    }
}
