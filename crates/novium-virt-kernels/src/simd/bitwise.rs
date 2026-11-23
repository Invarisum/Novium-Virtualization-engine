//! Native SIMD bitwise operations and BMI bit manipulation.
//!
//! Every operation has a scalar fallback plus SSE2 (128-bit) and AVX2
//! (256-bit) implementations, selected at runtime. These primitives are used
//! by quantizers/dequantizers for nibble extraction, sign masks, and
//! bit-packing — replacing branchy scalar loops with native logic.

/// Bitwise op selector — all six requested logic functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitOp {
    And,
    Or,
    Not,
    Xor,
    Nand,
    Nor,
}

impl BitOp {
    #[inline]
    fn scalar(self, a: u8, b: u8) -> u8 {
        match self {
            BitOp::And => a & b,
            BitOp::Or => a | b,
            BitOp::Not => !a,
            BitOp::Xor => a ^ b,
            BitOp::Nand => !(a & b),
            BitOp::Nor => !(a | b),
        }
    }
}

/// Apply a bitwise op elementwise: `out[i] = op(a[i], b[i])`.
/// For `Not`, `b` is ignored.
#[inline]
pub fn apply(op: BitOp, a: &[u8], b: &[u8], out: &mut [u8]) {
    debug_assert_eq!(a.len(), out.len());
    debug_assert!(op == BitOp::Not || b.len() >= a.len());
    #[cfg(target_arch = "x86_64")]
    {
        let f = super::features::features();
        if f.avx2 && a.len() >= 32 {
            unsafe { apply_avx2(op, a, b, out) };
            return;
        }
        if f.sse2 && a.len() >= 16 {
            unsafe { apply_sse2(op, a, b, out) };
            return;
        }
    }
    let n = a.len().min(out.len());
    for i in 0..n {
        out[i] = op.scalar(a[i], b.get(i).copied().unwrap_or(0));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_avx2(op: BitOp, a: &[u8], b: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = a.len().min(out.len());
    let mut i = 0usize;
    while i + 32 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let all1 = _mm256_set1_epi8(-1i8);
        let r = match op {
            BitOp::Not => _mm256_xor_si256(va, all1),
            _ => {
                let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
                match op {
                    BitOp::And => _mm256_and_si256(va, vb),
                    BitOp::Or => _mm256_or_si256(va, vb),
                    BitOp::Xor => _mm256_xor_si256(va, vb),
                    BitOp::Nand => _mm256_xor_si256(_mm256_and_si256(va, vb), all1),
                    BitOp::Nor => _mm256_xor_si256(_mm256_or_si256(va, vb), all1),
                    BitOp::Not => unreachable!(),
                }
            }
        };
        _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 32;
    }
    while i < n {
        out[i] = op.scalar(a[i], b.get(i).copied().unwrap_or(0));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn apply_sse2(op: BitOp, a: &[u8], b: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = a.len().min(out.len());
    let mut i = 0usize;
    while i + 16 <= n {
        let va = _mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
        let all1 = _mm_set1_epi8(-1i8);
        let r = match op {
            BitOp::Not => _mm_xor_si128(va, all1),
            _ => {
                let vb = _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i);
                match op {
                    BitOp::And => _mm_and_si128(va, vb),
                    BitOp::Or => _mm_or_si128(va, vb),
                    BitOp::Xor => _mm_xor_si128(va, vb),
                    BitOp::Nand => _mm_xor_si128(_mm_and_si128(va, vb), all1),
                    BitOp::Nor => _mm_xor_si128(_mm_or_si128(va, vb), all1),
                    BitOp::Not => unreachable!(),
                }
            }
        };
        _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, r);
        i += 16;
    }
    while i < n {
        out[i] = op.scalar(a[i], b.get(i).copied().unwrap_or(0));
        i += 1;
    }
}

/// Extract the low nibble of every byte (SIMD AND 0x0F).
#[inline]
pub fn lo_nibbles(bytes: &[u8], out: &mut [u8]) {
    let mask = [0x0Fu8; 32];
    apply(BitOp::And, bytes, &mask[..bytes.len().min(32)], out)
}

/// Extract the high nibble of every byte (SIMD shift + AND, SSSE3/AVX2).
#[inline]
pub fn hi_nibbles(bytes: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        let f = super::features::features();
        if f.avx2 && bytes.len() >= 32 {
            unsafe { hi_nibbles_avx2(bytes, out) };
            return;
        }
        if f.ssse3 && bytes.len() >= 16 {
            unsafe { hi_nibbles_ssse3(bytes, out) };
            return;
        }
    }
    for (o, &b) in out.iter_mut().zip(bytes) {
        *o = b >> 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hi_nibbles_avx2(bytes: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = bytes.len().min(out.len());
    let mask = _mm256_set1_epi8(0x0f);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i);
        let h = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
        _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, h);
        i += 32;
    }
    for j in i..n {
        out[j] = bytes[j] >> 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn hi_nibbles_ssse3(bytes: &[u8], out: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = bytes.len().min(out.len());
    let mask = _mm_set1_epi8(0x0f);
    let mut i = 0usize;
    while i + 16 <= n {
        let v = _mm_loadu_si128(bytes.as_ptr().add(i) as *const __m128i);
        let h = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 16;
    }
    for j in i..n {
        out[j] = bytes[j] >> 4;
    }
}

// ---- BMI1 / BMI2 bit manipulation -----------------------------------------

/// Parallel bit extract (BMI2 PEXT). Falls back to a scalar loop.
#[inline]
pub fn pext(src: u64, mask: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if super::features::features().bmi2 {
            unsafe {
                return _pext_u64(src, mask);
            }
        }
    }
    let mut out = 0u64;
    let mut k = 0u32;
    let mut m = mask;
    while m != 0 {
        let bit = m.trailing_zeros();
        if src & (1u64 << bit) != 0 {
            out |= 1u64 << k;
        }
        k += 1;
        m &= m - 1;
    }
    out
}

/// Parallel bit deposit (BMI2 PDEP). Falls back to a scalar loop.
#[inline]
pub fn pdep(src: u64, mask: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if super::features::features().bmi2 {
            unsafe {
                return _pdep_u64(src, mask);
            }
        }
    }
    let mut out = 0u64;
    let mut s = src;
    let mut m = mask;
    while m != 0 {
        let bit = m.trailing_zeros();
        if s & 1 != 0 {
            out |= 1u64 << bit;
        }
        s >>= 1;
        m &= m - 1;
    }
    out
}

/// Extract a bit field (BMI1 BEXTR). Falls back to scalar.
#[inline]
pub fn bextr(src: u64, start: u32, len: u32) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if super::features::features().bmi1 {
            unsafe {
                return _bextr_u64(src, start, len);
            }
        }
    }
    if start >= 64 {
        return 0;
    }
    let shift = start as u32;
    let m = if len >= 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    (src >> shift) & m
}

/// Count trailing zeros (BMI1 TZCNT, falls back to SSE4.2 POPCNT-era BSF).
#[inline]
pub fn tzcnt(x: u64) -> u32 {
    if x == 0 {
        return 64;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if super::features::features().bmi1 {
            unsafe {
                return _tzcnt_u64(x);
            }
        }
    }
    x.trailing_zeros()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn _pext_u64(src: u64, mask: u64) -> u64 {
    std::arch::x86_64::_pext_u64(src, mask)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn _pdep_u64(src: u64, mask: u64) -> u64 {
    std::arch::x86_64::_pdep_u64(src, mask)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1")]
unsafe fn _bextr_u64(src: u64, start: u32, len: u32) -> u64 {
    std::arch::x86_64::_bextr_u64(src, start, len)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1")]
unsafe fn _tzcnt_u64(x: u64) -> u32 {
    std::arch::x86_64::_tzcnt_u64(x) as u32
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn _pext_u64(_: u64, _: u64) -> u64 {
    0
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn _pdep_u64(_: u64, _: u64) -> u64 {
    0
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn _bextr_u64(_: u64, _: u32) -> u64 {
    0
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn _tzcnt_u64(_: u64) -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_logic_ops_match_scalar() {
        let a: Vec<u8> = (0..64).map(|i| i as u8).collect();
        let b: Vec<u8> = (0..64).map(|i| (i * 3 + 1) as u8).collect();
        for op in [
            BitOp::And,
            BitOp::Or,
            BitOp::Not,
            BitOp::Xor,
            BitOp::Nand,
            BitOp::Nor,
        ] {
            let mut out = vec![0u8; a.len()];
            apply(op, &a, &b, &mut out);
            for i in 0..a.len() {
                let want = match op {
                    BitOp::And => a[i] & b[i],
                    BitOp::Or => a[i] | b[i],
                    BitOp::Not => !a[i],
                    BitOp::Xor => a[i] ^ b[i],
                    BitOp::Nand => !(a[i] & b[i]),
                    BitOp::Nor => !(a[i] | b[i]),
                };
                assert_eq!(out[i], want, "{op:?} at {i}");
            }
        }
    }
    #[test]
    fn nibble_extraction() {
        let bytes: Vec<u8> = (0..32).map(|i| 0xA5 ^ i as u8).collect();
        let mut lo = vec![0u8; bytes.len()];
        let mut hi = vec![0u8; bytes.len()];
        lo_nibbles(&bytes, &mut lo);
        hi_nibbles(&bytes, &mut hi);
        for i in 0..bytes.len() {
            assert_eq!(lo[i], bytes[i] & 0x0f);
            assert_eq!(hi[i], bytes[i] >> 4);
        }
    }
    #[test]
    fn bmi_matches_scalar() {
        let src = 0xF0F0_5A5A_1234_5678u64;
        let mask = 0x00FF_00FF_FFFF_000Fu64;
        assert_eq!(pext(src, mask), {
            let mut out = 0u64;
            let mut k = 0;
            let mut m = mask;
            while m != 0 {
                let b = m.trailing_zeros();
                if src & (1 << b) != 0 {
                    out |= 1 << k;
                }
                k += 1;
                m &= m - 1;
            }
            out
        });
        let p = pext(src, mask);
        assert_eq!(pdep(p, mask), src & mask);
        assert_eq!(bextr(src, 8, 16), (src >> 8) & 0xFFFF);
        assert_eq!(tzcnt(src), src.trailing_zeros());
    }
}
