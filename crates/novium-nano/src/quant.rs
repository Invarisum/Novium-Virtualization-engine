//! Dequantization helpers for the quantizedtensor types supported by nano.
//!
//! All byte order is little-endian, matching GGUF on-disk layout.

use crate::{NanoError, NanoResult};

/// Convert an IEEE-754 binary16 (bits in `u16`) to binary32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32 & 0x8000) << 16) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half: normalize into a normal f32.
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let exp_bits = (e + 127) as u32;
        f32::from_bits(sign | (exp_bits << 23) | (m << 13))
    } else if exp == 0x1f {
        if mant == 0 {
            f32::from_bits(sign | 0x7f80_0000)
        } else {
            f32::from_bits(sign | 0x7fc0_0000)
        }
    } else {
        // Note: `exp` is u32 and can be < 15 for small scales, so add the
        // f32 bias before subtracting the half bias to avoid underflow.
        let exp_bits = (exp + 127 - 15) << 23;
        f32::from_bits(sign | exp_bits | (mant << 13))
    }
}

/// Convert a binary32 to IEEE-754 binary16 (bits in `u16`).
///
/// Rounds the significand to nearest (ties away from zero) and saturates
/// overflow to infinity. Values too small for a half subnormal become zero.
/// Used to store Q8_0 block scales, so it must not require `libm`.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // NaN / infinity.
        return sign | 0x7c00 | (((mant != 0) as u16) << 9);
    }

    // Half biased exponent (f32 biased exp - 127 + 15).
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00; // overflow -> infinity
    }
    if e <= 0 {
        // Subnormal half (or zero). `m` includes the implicit f32 leading 1.
        if e < -10 {
            return sign; // rounds to zero
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        if shift >= 32 {
            return sign;
        }
        return sign | (((m + half) >> shift) as u16);
    }

    // Normal half: 10 significand bits, round to nearest (ties away).
    sign | (((e as u16) << 10) | (((mant + 0x1000) >> 13) as u16))
}

/// Convert a bfloat16 (bits in `u16`) to binary32 by zero-extending the
/// significand into the low 16 bits.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Dequantize one quantizedQ4_0 block (18 bytes) into 32 floats.
///
/// Layout: 2 bytes of little-endian f16 scale, then 16 bytes holding 32
/// 4-bit values (low nibble first). Each nibble is signed in `[-8, 7]` and
/// multiplied by the scale.
pub fn dequant_q4_0_block(block: &[u8; 18], dst: &mut [f32; 32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut j = 0;
    while j < 16 {
        let byte = block[2 + j];
        let x0 = (byte & 0x0f) as i32 - 8;
        let x1 = (byte >> 4) as i32 - 8;
        dst[2 * j] = x0 as f32 * d;
        dst[2 * j + 1] = x1 as f32 * d;
        j += 1;
    }
}

/// Dequantize one quantizedQ8_0 block (34 bytes) into 32 floats.
///
/// Layout: 2 bytes of little-endian f16 scale, then 32 signed bytes.
pub fn dequant_q8_0_block(block: &[u8; 34], dst: &mut [f32; 32]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut i = 0;
    while i < 32 {
        dst[i] = (block[2 + i] as i8) as f32 * d;
        i += 1;
    }
}

/// Quantize 32 floats into one quantizedQ8_0 block (34 bytes).
///
/// The per-block scale is `amax / 127` stored as f16; the quantization then
/// uses that *rounded* scale so dequantization reproduces the values as
/// closely as possible. This is used for the optional quantized KV cache.
pub fn quantize_q8_0_block(src: &[f32; 32], dst: &mut [u8; 34]) {
    let mut amax = 0.0_f32;
    let mut i = 0;
    while i < 32 {
        let a = if src[i] < 0.0 { -src[i] } else { src[i] };
        if a > amax {
            amax = a;
        }
        i += 1;
    }

    let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
    let scale_h = f32_to_f16(scale);
    dst[0..2].copy_from_slice(&scale_h.to_le_bytes());

    if scale == 0.0 {
        i = 0;
        while i < 32 {
            dst[2 + i] = 0;
            i += 1;
        }
        return;
    }

    // Use the f16-rounded scale: that is the exact value dequant will apply.
    let d = f16_to_f32(scale_h);
    let inv = 1.0 / d;
    i = 0;
    while i < 32 {
        let q = src[i] * inv;
        let mut qi = q.round() as i32;
        if qi > 127 {
            qi = 127;
        } else if qi < -127 {
            qi = -127;
        }
        dst[2 + i] = qi as i8 as u8;
        i += 1;
    }
}

/// Dequantize `dst.len()` elements of the given quantizedtype from `src`,
/// starting at flat element index `start_elem`.
///
/// Element-granular starting offsets let callers dequantize a single weight
/// row even when the row's element count is not a multiple of the 32-element
/// block size used by the quantized types. Whole blocks are decoded and the
/// relevant slice is copied out.
pub fn dequant_slice(
    typ: u32,
    src: &[u8],
    start_elem: usize,
    dst: &mut [f32],
) -> NanoResult<()> {
    match typ {
        0 => {
            // F32
            let off = start_elem
                .checked_mul(4)
                .ok_or(NanoError::BufferTooSmall)?;
            let need = dst
                .len()
                .checked_mul(4)
                .ok_or(NanoError::BufferTooSmall)?;
            if off.checked_add(need).ok_or(NanoError::BufferTooSmall)? > src.len() {
                return Err(NanoError::BufferTooSmall);
            }
            let mut i = 0;
            while i < dst.len() {
                let o = off + i * 4;
                dst[i] = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
                i += 1;
            }
            Ok(())
        }
        1 => {
            // F16
            let off = start_elem
                .checked_mul(2)
                .ok_or(NanoError::BufferTooSmall)?;
            let need = dst
                .len()
                .checked_mul(2)
                .ok_or(NanoError::BufferTooSmall)?;
            if off.checked_add(need).ok_or(NanoError::BufferTooSmall)? > src.len() {
                return Err(NanoError::BufferTooSmall);
            }
            let mut i = 0;
            while i < dst.len() {
                let o = off + i * 2;
                dst[i] = f16_to_f32(u16::from_le_bytes([src[o], src[o + 1]]));
                i += 1;
            }
            Ok(())
        }
        30 => {
            // BF16
            let off = start_elem
                .checked_mul(2)
                .ok_or(NanoError::BufferTooSmall)?;
            let need = dst
                .len()
                .checked_mul(2)
                .ok_or(NanoError::BufferTooSmall)?;
            if off.checked_add(need).ok_or(NanoError::BufferTooSmall)? > src.len() {
                return Err(NanoError::BufferTooSmall);
            }
            let mut i = 0;
            while i < dst.len() {
                let o = off + i * 2;
                dst[i] = bf16_to_f32(u16::from_le_bytes([src[o], src[o + 1]]));
                i += 1;
            }
            Ok(())
        }
        2 | 8 => {
            // Q4_0 (18 bytes/block) or Q8_0 (34 bytes/block), 32 elems/block.
            let block_bytes = if typ == 2 { 18 } else { 34 };
            let mut produced = 0;
            let mut elem = start_elem;
            while produced < dst.len() {
                let block = elem / 32;
                let within = elem % 32;
                let off = block
                    .checked_mul(block_bytes)
                    .ok_or(NanoError::BufferTooSmall)?;
                if off + block_bytes > src.len() {
                    return Err(NanoError::BufferTooSmall);
                }
                let mut tmp = [0f32; 32];
                if typ == 2 {
                    let mut b = [0u8; 18];
                    b.copy_from_slice(&src[off..off + 18]);
                    dequant_q4_0_block(&b, &mut tmp);
                } else {
                    let mut b = [0u8; 34];
                    b.copy_from_slice(&src[off..off + 34]);
                    dequant_q8_0_block(&b, &mut tmp);
                }
                let n = core::cmp::min(32 - within, dst.len() - produced);
                dst[produced..produced + n].copy_from_slice(&tmp[within..within + n]);
                produced += n;
                elem += n;
            }
            Ok(())
        }
        _ => Err(NanoError::UnsupportedTensorType),
    }
}

/// Dequantize `dst.len()` elements of the given quantizedtype from `src`.
///
/// `dst.len()` is treated as the exact element count to produce. For
/// quantized blocks this allows a sliced row whose element count is not a
/// multiple of 32: whole blocks are decoded and the tail is copied out.
pub fn dequant_into(typ: u32, src: &[u8], dst: &mut [f32]) -> NanoResult<()> {
    dequant_slice(typ, src, 0, dst)
}
