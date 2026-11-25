//! Fused dequantize-and-dot kernels with native SIMD.
//!
//! These stream packed quant bytes directly into an FMA accumulator, avoiding
//! the intermediate f32 row buffer that the generic dequant-then-dot path
//! pays for. Each format dispatches to the widest ISA available.

#[inline]
pub(crate) fn f16_to_f32_public(h: u16) -> f32 {
    f16_to_f32(h)
}

#[inline(never)]
fn f16_to_f32(h: u16) -> f32 {
    // Exact bit construction — `powi` miscompiles inside target_feature fns.
    let neg = h & 0x8000 != 0;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x03ff) as u32;
    let val = if exp == 0 {
        (mant as f32) * (1.0 / 16_777_216.0) // 2^-24
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        // 2^(exp-15) built exactly from the exponent field (f32 bias 127).
        let pow2 = f32::from_bits(((exp + 112) as u32) << 23);
        (1.0 + (mant as f32) * (1.0 / 1024.0)) * pow2
    };
    if neg {
        -val
    } else {
        val
    }
}
#[inline]
fn f32_to_f16(x: f32) -> u16 {
    if x == 0.0 {
        return 0;
    }
    let sign = if x < 0.0 { 0x8000u16 } else { 0 };
    let a = x.abs();
    if a > 65504.0 {
        return sign | 0x7c00;
    }
    if a < 6.103515625e-5 {
        let m = (a * 2.0f32.powi(24)).round() as u16;
        return sign | m.min(0x03ff);
    }
    let exp = a.log2().floor() as i32;
    let m = ((a / 2.0f32.powi(exp) - 1.0) * 1024.0).round() as u16;
    let e = (exp + 15) as u16;
    sign | (e << 10) | (m & 0x03ff)
}

/// Fused Q8_0 dot: `packed` is a sequence of (f16 scale, 32×i8) blocks (34 B).
/// Returns the dot product with `x` (length must be a multiple of 32).
pub fn byte8_fused_dot(x: &[f32], packed: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let f = super::features::features();
        if f.avx2 && f.fma3 {
            unsafe {
                return byte8_dot_avx2_fma(x, packed);
            }
        }
        if f.avx2 {
            unsafe {
                return byte8_dot_avx2(x, packed);
            }
        }
        if f.sse41 {
            unsafe {
                return byte8_dot_sse2(x, packed);
            }
        }
    }
    byte8_dot_scalar(x, packed)
}

fn byte8_dot_scalar(x: &[f32], packed: &[u8]) -> f32 {
    let mut total = 0.0f32;
    let mut p = 0usize;
    let mut j = 0usize;
    while p + 34 <= packed.len() && j + 32 <= x.len() {
        let scale = f16_to_f32(u16::from_le_bytes([packed[p], packed[p + 1]]));
        for k in 0..32 {
            total += x[j + k] * (packed[p + 2 + k] as i8) as f32 * scale;
        }
        p += 34;
        j += 32;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn byte8_dot_avx2_fma(x: &[f32], packed: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut p = 0usize;
    let mut j = 0usize;
    while p + 34 <= packed.len() && j + 32 <= x.len() {
        let h = u16::from_le_bytes([packed[p], packed[p + 1]]);
        let scale = _mm256_set1_ps(f16_to_f32(h));
        let q = _mm256_loadu_si256(packed.as_ptr().add(p + 2) as *const __m256i);
        let lo128 = _mm256_castsi256_si128(q);
        let hi128 = _mm256_extracti128_si256(q, 1);
        let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128));
        let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)));
        let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128));
        let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)));
        acc = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(j)),
            _mm256_mul_ps(v0, scale),
            acc,
        );
        acc = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(j + 8)),
            _mm256_mul_ps(v1, scale),
            acc,
        );
        acc = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(j + 16)),
            _mm256_mul_ps(v2, scale),
            acc,
        );
        acc = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(j + 24)),
            _mm256_mul_ps(v3, scale),
            acc,
        );
        p += 34;
        j += 32;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    ((buf[0] + buf[1]) + (buf[2] + buf[3])) + ((buf[4] + buf[5]) + (buf[6] + buf[7]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn byte8_dot_avx2(x: &[f32], packed: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut p = 0usize;
    let mut j = 0usize;
    while p + 34 <= packed.len() && j + 32 <= x.len() {
        let scale = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([packed[p], packed[p + 1]])));
        let q = _mm256_loadu_si256(packed.as_ptr().add(p + 2) as *const __m256i);
        let lo128 = _mm256_castsi256_si128(q);
        let hi128 = _mm256_extracti128_si256(q, 1);
        let qv = [
            _mm256_cvtepi8_epi32(lo128),
            _mm256_cvtepi8_epi32(_mm_srli_si128(lo128, 8)),
            _mm256_cvtepi8_epi32(hi128),
            _mm256_cvtepi8_epi32(_mm_srli_si128(hi128, 8)),
        ];
        for k in 0..4 {
            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(qv[k]), scale);
            acc = _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(j + k * 8)), v),
                acc,
            );
        }
        p += 34;
        j += 32;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    ((buf[0] + buf[1]) + (buf[2] + buf[3])) + ((buf[4] + buf[5]) + (buf[6] + buf[7]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn byte8_dot_sse2(x: &[f32], packed: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm_setzero_ps();
    let mut p = 0usize;
    let mut j = 0usize;
    while p + 34 <= packed.len() && j + 32 <= x.len() {
        let scale = _mm_set1_ps(f16_to_f32(u16::from_le_bytes([packed[p], packed[p + 1]])));
        for chunk in 0..8 {
            let q = _mm_loadu_si128(packed.as_ptr().add(p + 2 + chunk * 4) as *const __m128i);
            let v = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q)), scale);
            acc = _mm_add_ps(
                _mm_mul_ps(_mm_loadu_ps(x.as_ptr().add(j + chunk * 4)), v),
                acc,
            );
        }
        p += 34;
        j += 32;
    }
    let mut buf = [0.0f32; 4];
    _mm_storeu_ps(buf.as_mut_ptr(), acc);
    let mut s = buf.iter().sum::<f32>();
    while j < x.len() && p + 2 <= packed.len() {
        s += x[j] * (packed[p + 2 + (j % 32)] as i8) as f32;
        j += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn reduce(
    acc: std::arch::x86_64::__m256,
    _x: &[f32],
    _packed: &[u8],
    _p: usize,
    _j: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    ((buf[0] + buf[1]) + (buf[2] + buf[3])) + ((buf[4] + buf[5]) + (buf[6] + buf[7]))
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn reduce(_: f32, _: &[f32], _: &[u8], _: usize, _: usize) -> f32 {
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cvtepi8_smoke() {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn cv(lo: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m256i {
            std::arch::x86_64::_mm256_cvtepi8_epi32(lo)
        }
        let bytes = [1i8; 16];
        let m = unsafe { std::arch::x86_64::_mm_loadu_si128(bytes.as_ptr() as *const _) };
        if std::arch::is_x86_feature_detected!("avx2") {
            let v = unsafe { cv(m) };
            let mut out = [0i32; 8];
            unsafe { std::arch::x86_64::_mm256_storeu_si256(out.as_mut_ptr() as *mut _, v) };
            assert_eq!(out, [1i32; 8], "cvtepi8 smoke: {:?}", out);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f16_helper_exact() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x3400), 0.25);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
    }

    #[test]
    fn q8_0_fused_simple() {
        // scale=1.0 (f16 0x3C00), 32 values of +1, x all +1 => dot = 32
        let mut packed = vec![0u8; 34];
        packed[0] = 0x00;
        packed[1] = 0x3C;
        for i in 0..32 {
            packed[2 + i] = 1;
        }
        let x = vec![1.0f32; 32];
        let got = byte8_fused_dot(&x, &packed);
        assert_eq!(got, 32.0, "simple q8_0 fused dot got {got}");
    }

    #[test]
    fn q8_0_fused_matches_scalar() {
        let n = 128usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 64.0) * 0.01).collect();
        let mut packed = Vec::new();
        let mut p = 0usize;
        while p < n {
            let vals: Vec<i8> = (0..32).map(|k| ((p + k) as i8 % 60) - 30).collect();
            let scale = 0.25f32;
            packed.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            packed.extend(vals.iter().map(|&v| v as u8));
            p += 32;
        }
        let want = byte8_dot_scalar(&x, &packed);
        let got = byte8_fused_dot(&x, &packed);
        assert!(
            (got - want).abs() <= want.abs() * 1e-4 + 1e-4,
            "got={got} want={want}"
        );
    }
}
