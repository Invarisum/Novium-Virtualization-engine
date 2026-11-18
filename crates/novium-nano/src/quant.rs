//! Dequantization helpers for the GGML tensor types supported by nano.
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
        let exp_bits = (exp - 15 + 127) << 23;
        f32::from_bits(sign | exp_bits | (mant << 13))
    }
}

/// Convert a bfloat16 (bits in `u16`) to binary32 by zero-extending the
/// significand into the low 16 bits.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Dequantize one GGML Q4_0 block (18 bytes) into 32 floats.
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

/// Dequantize one GGML Q8_0 block (34 bytes) into 32 floats.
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

/// Dequantize `dst.len()` elements of the given GGML type from `src`.
///
/// `dst.len()` is treated as the exact element count to produce. For
/// quantized blocks this allows a sliced row whose element count is not a
/// multiple of 32: whole blocks are decoded and the tail is copied out.
pub fn dequant_into(typ: u32, src: &[u8], dst: &mut [f32]) -> NanoResult<()> {
    match typ {
        0 => {
            // F32
            let need = dst
                .len()
                .checked_mul(4)
                .ok_or(NanoError::BufferTooSmall)?;
            if src.len() < need {
                return Err(NanoError::BufferTooSmall);
            }
            let mut i = 0;
            while i < dst.len() {
                let o = i * 4;
                dst[i] = f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
                i += 1;
            }
            Ok(())
        }
        1 => {
            // F16
            let need = dst
                .len()
                .checked_mul(2)
                .ok_or(NanoError::BufferTooSmall)?;
            if src.len() < need {
                return Err(NanoError::BufferTooSmall);
            }
            let mut i = 0;
            while i < dst.len() {
                let o = i * 2;
                dst[i] = f16_to_f32(u16::from_le_bytes([src[o], src[o + 1]]));
                i += 1;
            }
            Ok(())
        }
        30 => {
            // BF16
            let need = dst
                .len()
                .checked_mul(2)
                .ok_or(NanoError::BufferTooSmall)?;
            if src.len() < need {
                return Err(NanoError::BufferTooSmall);
            }
            let mut i = 0;
            while i < dst.len() {
                let o = i * 2;
                dst[i] = bf16_to_f32(u16::from_le_bytes([src[o], src[o + 1]]));
                i += 1;
            }
            Ok(())
        }
        2 => {
            // Q4_0: 18 bytes per 32 elements.
            let mut produced = 0;
            let mut off = 0;
            while produced < dst.len() {
                if off + 18 > src.len() {
                    return Err(NanoError::BufferTooSmall);
                }
                let mut block = [0u8; 18];
                block.copy_from_slice(&src[off..off + 18]);
                let mut tmp = [0f32; 32];
                dequant_q4_0_block(&block, &mut tmp);
                let n = core::cmp::min(32, dst.len() - produced);
                dst[produced..produced + n].copy_from_slice(&tmp[..n]);
                produced += n;
                off += 18;
            }
            Ok(())
        }
        8 => {
            // Q8_0: 34 bytes per 32 elements.
            let mut produced = 0;
            let mut off = 0;
            while produced < dst.len() {
                if off + 34 > src.len() {
                    return Err(NanoError::BufferTooSmall);
                }
                let mut block = [0u8; 34];
                block.copy_from_slice(&src[off..off + 34]);
                let mut tmp = [0f32; 32];
                dequant_q8_0_block(&block, &mut tmp);
                let n = core::cmp::min(32, dst.len() - produced);
                dst[produced..produced + n].copy_from_slice(&tmp[..n]);
                produced += n;
                off += 34;
            }
            Ok(())
        }
        _ => Err(NanoError::UnsupportedTensorType),
    }
}
