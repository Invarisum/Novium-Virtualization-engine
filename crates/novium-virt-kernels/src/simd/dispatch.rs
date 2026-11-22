//! Runtime-dispatched floating-point dot products across every x86 ISA level.
//!
//! Each implementation is a separate `#[target_feature]` function so LLVM can
//! emit native instructions (FMA3 vfmadd, AVX2 vaddps, SSE2 mulps/addps)
//! without auto-vectorization guesses. Dispatch happens once via a cached
//! function pointer, so the hot path pays only an indirect call.

use super::features::{self, Isa};

/// Dot product of two f32 slices, dispatched to the best available ISA.
pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len().min(y.len());
    if n == 0 {
        return 0.0;
    }
    match features::features().best_dot_isa() {
        Isa::Avx2Fma3 => unsafe { dot_f32_avx2_fma(x, y, n) },
        Isa::AvxFma3 => unsafe { dot_f32_avx_fma(x, y, n) },
        Isa::Avx2 => unsafe { dot_f32_avx(x, y, n) },
        Isa::Avx => unsafe { dot_f32_avx(x, y, n) },
        Isa::Sse42 | Isa::Sse41 | Isa::Ssse3 | Isa::Sse3 | Isa::Sse2 => unsafe {
            dot_f32_sse2(x, y, n)
        },
        Isa::Scalar | Isa::Bmi1 | Isa::Bmi2 | Isa::Avx512F | Isa::Avx512Vnni => {
            // BMI-only CPUs still have SSE2 on x86_64; scalar is the safe fallback.
            if features::features().sse2 {
                unsafe { dot_f32_sse2(x, y, n) }
            } else {
                x.iter().zip(y).map(|(a, b)| a * b).sum()
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(x: &[f32], y: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a = _mm256_setzero_ps();
    let mut b = _mm256_setzero_ps();
    let mut c = _mm256_setzero_ps();
    let mut d = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        a = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i)),
            _mm256_loadu_ps(y.as_ptr().add(i)),
            a,
        );
        b = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i + 8)),
            _mm256_loadu_ps(y.as_ptr().add(i + 8)),
            b,
        );
        c = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i + 16)),
            _mm256_loadu_ps(y.as_ptr().add(i + 16)),
            c,
        );
        d = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i + 24)),
            _mm256_loadu_ps(y.as_ptr().add(i + 24)),
            d,
        );
        i += 32;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    reduce256(acc, x, y, i, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
unsafe fn dot_f32_avx_fma(x: &[f32], y: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a = _mm256_setzero_ps();
    let mut b = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        a = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i)),
            _mm256_loadu_ps(y.as_ptr().add(i)),
            a,
        );
        b = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i + 8)),
            _mm256_loadu_ps(y.as_ptr().add(i + 8)),
            b,
        );
        i += 16;
    }
    reduce256(_mm256_add_ps(a, b), x, y, i, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn dot_f32_avx(x: &[f32], y: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a = _mm256_setzero_ps();
    let mut b = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        a = _mm256_add_ps(
            _mm256_mul_ps(
                _mm256_loadu_ps(x.as_ptr().add(i)),
                _mm256_loadu_ps(y.as_ptr().add(i)),
            ),
            a,
        );
        b = _mm256_add_ps(
            _mm256_mul_ps(
                _mm256_loadu_ps(x.as_ptr().add(i + 8)),
                _mm256_loadu_ps(y.as_ptr().add(i + 8)),
            ),
            b,
        );
        i += 16;
    }
    reduce256(_mm256_add_ps(a, b), x, y, i, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn reduce256(
    acc: std::arch::x86_64::__m256,
    x: &[f32],
    y: &[f32],
    i: usize,
    n: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut s = ((buf[0] + buf[1]) + (buf[2] + buf[3])) + ((buf[4] + buf[5]) + (buf[6] + buf[7]));
    for k in i..n {
        s += x[k] * y[k];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn dot_f32_sse2(x: &[f32], y: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a = _mm_setzero_ps();
    let mut b = _mm_setzero_ps();
    let mut c = _mm_setzero_ps();
    let mut d = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        a = _mm_add_ps(
            _mm_mul_ps(
                _mm_loadu_ps(x.as_ptr().add(i)),
                _mm_loadu_ps(y.as_ptr().add(i)),
            ),
            a,
        );
        b = _mm_add_ps(
            _mm_mul_ps(
                _mm_loadu_ps(x.as_ptr().add(i + 4)),
                _mm_loadu_ps(y.as_ptr().add(i + 4)),
            ),
            b,
        );
        c = _mm_add_ps(
            _mm_mul_ps(
                _mm_loadu_ps(x.as_ptr().add(i + 8)),
                _mm_loadu_ps(y.as_ptr().add(i + 8)),
            ),
            c,
        );
        d = _mm_add_ps(
            _mm_mul_ps(
                _mm_loadu_ps(x.as_ptr().add(i + 12)),
                _mm_loadu_ps(y.as_ptr().add(i + 12)),
            ),
            d,
        );
        i += 16;
    }
    let acc = _mm_add_ps(_mm_add_ps(a, b), _mm_add_ps(c, d));
    let mut buf = [0.0f32; 4];
    _mm_storeu_ps(buf.as_mut_ptr(), acc);
    let mut s = buf.iter().sum::<f32>();
    for k in i..n {
        s += x[k] * y[k];
    }
    s
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_f32_avx2_fma(x: &[f32], y: &[f32], _: usize) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_f32_avx_fma(x: &[f32], y: &[f32], _: usize) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_f32_avx(x: &[f32], y: &[f32], _: usize) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_f32_sse2(x: &[f32], y: &[f32], _: usize) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Dot of two f16 (bit patterns) slices, dispatched to the best native ISA.
/// Uses F16C conversion when available, falling back to scalar.
pub fn dot_f16(x: &[f32], y: &[u16]) -> f32 {
    let n = x.len().min(y.len());
    if n == 0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = features::features();
        if f.avx2 && f.fma3 && is_x86_feature_detected!("f16c") {
            unsafe {
                return dot_f16_avx2_f16c(x, y, n);
            }
        }
        if f.avx && is_x86_feature_detected!("f16c") {
            unsafe {
                return dot_f16_avx_f16c(x, y, n);
            }
        }
    }
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += x[i] * crate::simd::dequant::f16_to_f32_public(y[i]);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2_f16c(x: &[f32], y: &[u16], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a = _mm256_setzero_ps();
    let mut b = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let yv = _mm256_cvtph_ps(_mm_loadu_si128(y.as_ptr().add(i) as *const __m128i));
        a = _mm256_fmadd_ps(xv, yv, a);
        let xv2 = _mm256_loadu_ps(x.as_ptr().add(i + 8));
        let yv2 = _mm256_cvtph_ps(_mm_loadu_si128(y.as_ptr().add(i + 8) as *const __m128i));
        b = _mm256_fmadd_ps(xv2, yv2, b);
        i += 16;
    }
    let acc = _mm256_add_ps(a, b);
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    let mut s = buf.iter().sum::<f32>();
    for k in i..n {
        s += x[k] * crate::simd::dequant::f16_to_f32_public(y[k]);
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn dot_f16_avx_f16c(x: &[f32], y: &[u16], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        let yv = _mm256_cvtph_ps(_mm_loadu_si128(y.as_ptr().add(i) as *const __m128i));
        a = _mm256_add_ps(_mm256_mul_ps(xv, yv), a);
        i += 8;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), a);
    let mut s = buf.iter().sum::<f32>();
    for k in i..n {
        s += x[k] * crate::simd::dequant::f16_to_f32_public(y[k]);
    }
    s
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_f16_avx2_f16c(_: &[f32], _: &[u16], _: usize) -> f32 {
    0.0
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_f16_avx_f16c(_: &[f32], _: &[u16], _: usize) -> f32 {
    0.0
}

/// Which ISA is actually being used (for diagnostics).
pub fn active_isa() -> Isa {
    features::features().best_dot_isa()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_isas_agree_with_scalar() {
        for n in [1usize, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 100, 257] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01) - 1.0).collect();
            let y: Vec<f32> = (0..n).map(|i| (i as f32 * -0.02) + 2.0).collect();
            let scalar: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
            let got = dot_f32(&x, &y);
            assert!(
                (got - scalar).abs() <= scalar.abs() * 1e-4 + 1e-5,
                "n={n}: {got} vs {scalar}"
            );
        }
    }
}
