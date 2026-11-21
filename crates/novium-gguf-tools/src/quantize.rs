//! Faithful GGUF block encoders used by [`crate::quantize_file`].
//!
//! Every source tensor is first dequantized with
//! `novium_virt_llm::model::quant::dequantize` (which understands all GGUF
//! block layouts supported by the engine) and then re-encoded into the
//! requested target block format. The scales written by the encoders are
//! round-tripped through the engine's `f16_to_f32` so the stored scale is
//! exactly the one used during quantization.

use crate::QuantTarget;
use anyhow::{anyhow, Result};
use novium_virt_llm::model::gguf::GgufTensorType;
use novium_virt_llm::model::quant::{dequantize, f16_to_f32};

/// Dequantize a source tensor and re-encode it for `target`.
pub(crate) fn requantize(
    source: GgufTensorType,
    raw: &[u8],
    num_elements: usize,
    target: QuantTarget,
) -> Result<(GgufTensorType, Vec<u8>)> {
    let values = dequantize(source, raw, num_elements).map_err(|e| {
        anyhow!(
            "cannot dequantize source tensor of type {:?}: {}",
            source,
            e
        )
    })?;
    let data = match target {
        QuantTarget::Q8_0 => encode_q8_0(&values),
        QuantTarget::Q4_0 => encode_q4_0(&values),
        QuantTarget::Q4K => encode_q4k(&values),
        QuantTarget::Mxfp4 => encode_mxfp4(&values),
    };
    Ok((target.tensor_type(), data))
}

// ---------------------------------------------------------------------------
// IEEE binary16 encoder (mirror of the engine's `f16_to_f32` decoder)
// ---------------------------------------------------------------------------

/// Convert an `f32` to the IEEE-754 binary16 bit pattern used by GGUF block
/// scales. Rounding is to nearest, ties to even.
pub(crate) fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf / NaN.
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }

    // f32 unbiased exponent -> f16 biased exponent.
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00; // overflow to infinity
    }

    if e <= 0 {
        if e < -10 {
            return sign; // below half of the smallest subnormal
        }
        // Subnormal: m = (2^23 + frac) * 2^(e - 14).
        let shift = (14 - e) as u32; // 14..=24
        let significand = frac | 0x0080_0000;
        let mut m = significand >> shift;
        let rem = significand & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (m & 1) != 0) {
            m += 1;
        }
        if m >= 0x400 {
            return sign | 0x0400; // rounded up to the smallest normal
        }
        return sign | m as u16;
    }

    // Normal: keep the top 10 mantissa bits with round-to-nearest-even.
    let mut m = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
        m += 1;
        if m == 0x400 {
            return sign | (((e + 1) as u16) << 10);
        }
    }
    sign | ((e as u16) << 10) | (m as u16)
}

fn pad_to_block(values: &[f32], block: usize) -> Vec<f32> {
    let padded_len = (values.len() + block - 1) / block * block;
    let mut out = vec![0.0f32; padded_len];
    out[..values.len()].copy_from_slice(values);
    out
}

fn abs_max(values: &[f32]) -> f32 {
    values.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()))
}

// ---------------------------------------------------------------------------
// Q8_0: f16 scale + 32 signed bytes (34 bytes / 32 values)
// ---------------------------------------------------------------------------

fn encode_q8_0(values: &[f32]) -> Vec<u8> {
    let values = pad_to_block(values, 32);
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for chunk in values.chunks_exact(32) {
        let dh = f32_to_f16(abs_max(chunk) / 127.0);
        let d = f16_to_f32(dh);
        out.extend_from_slice(&dh.to_le_bytes());
        for &v in chunk {
            let q = if d == 0.0 {
                0i32
            } else {
                (v / d).round() as i32
            };
            out.push(q.clamp(-127, 127) as i8 as u8);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Q4_0: f16 scale + 16 bytes of two 4-bit signed nibbles (18 bytes / 32 vals)
// ---------------------------------------------------------------------------

#[inline]
fn quant4(v: f32, d: f32) -> u8 {
    let q = if d == 0.0 {
        8i32
    } else {
        ((v / d).round() as i32).clamp(-8, 7) + 8
    };
    q as u8
}

fn encode_q4_0(values: &[f32]) -> Vec<u8> {
    let values = pad_to_block(values, 32);
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for chunk in values.chunks_exact(32) {
        // GGUF Q4_0 is symmetric around zero: values are (q - 8) * d,
        // q in [0, 15], so the representable magnitude is 8 * d.
        let dh = f32_to_f16(abs_max(chunk) / 8.0);
        let d = f16_to_f32(dh);
        out.extend_from_slice(&dh.to_le_bytes());
        for j in 0..16 {
            let lo = quant4(chunk[j], d);
            let hi = quant4(chunk[j + 16], d);
            out.push(lo | (hi << 4));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// MXFP4: E8M0 power-of-two scale + 16 FP4 nibbles (17 bytes / 32 values)
// ---------------------------------------------------------------------------

/// Doubled e2m1 code book, matching the engine's dequantizer.
const FP4_CODES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Real (non-halved) E8M0 scale: `2^(x - 127)` for x in 1..=254.
#[inline]
fn mxfp4_scale(x: u8) -> f32 {
    if x == 0 {
        f32::from_bits(0x0040_0000) // 2^-127
    } else {
        f32::from_bits((x as u32) << 23) // 2^(x - 127)
    }
}

#[inline]
fn quant_fp4(v: f32, scale: f32) -> u8 {
    // Compare against doubled code values: actual = code / 2 * scale,
    // i.e. 2 * v / scale is compared with the doubled code book.
    let target = if scale == 0.0 { 0.0 } else { 2.0 * v / scale };
    let mut best = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, &code) in FP4_CODES.iter().enumerate() {
        let dist = (code as f32 - target).abs();
        if dist < best_dist {
            best_dist = dist;
            best = i;
        }
    }
    best as u8
}

fn encode_mxfp4(values: &[f32]) -> Vec<u8> {
    let values = pad_to_block(values, 32);
    let mut out = Vec::with_capacity(values.len() / 32 * 17);
    for chunk in values.chunks_exact(32) {
        let amax = abs_max(chunk);
        // The largest e2m1 magnitude is 6, so pick scale ~= amax / 6.
        let x = if amax == 0.0 || !amax.is_finite() {
            127
        } else {
            ((amax / 6.0).log2().round() as i32 + 127).clamp(1, 254) as u8
        };
        let scale = mxfp4_scale(x);
        out.push(x);
        for j in 0..16 {
            let lo = quant_fp4(chunk[j], scale);
            let hi = quant_fp4(chunk[j + 16], scale);
            out.push(lo | (hi << 4));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Q4_K: super-block (f16 d + f16 dmin + 12 packed scale/min bytes +
// 128 quantized nibbles = 144 bytes / 256 values), eight sub-blocks of 32.
// ---------------------------------------------------------------------------

#[inline]
fn quant_q4k(v: f32, d: f32, min: f32) -> u8 {
    let q = if d == 0.0 {
        0i32
    } else {
        ((v + min) / d).round() as i32
    };
    q.clamp(0, 15) as u8
}

fn encode_q4k(values: &[f32]) -> Vec<u8> {
    let values = pad_to_block(values, 256);
    let mut out = Vec::with_capacity(values.len() / 256 * 144);

    for block in values.chunks_exact(256) {
        // Per sub-block: choose a scale d_i and an offset m_i so that
        // value ~= d_i * q - m_i with q in [0, 15]. `m_i` is stored unsigned
        // (dmin * code), so a non-negative minimum uses m_i = 0 and spans
        // [0, 15 * d_i]; a negative minimum uses m_i = -min.
        let mut sub_d = [0.0f32; 8];
        let mut sub_m = [0.0f32; 8];
        let mut dmax = 0.0f32;
        let mut mmax = 0.0f32;
        for (i, sub) in block.chunks_exact(32).enumerate() {
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &v in sub {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
            if min >= 0.0 {
                sub_m[i] = 0.0;
                sub_d[i] = max / 15.0;
            } else {
                sub_m[i] = -min;
                sub_d[i] = (max - min) / 15.0;
            }
            dmax = dmax.max(sub_d[i]);
            mmax = mmax.max(sub_m[i]);
        }

        let super_dh = f32_to_f16(dmax / 63.0);
        let super_d = f16_to_f32(super_dh);
        let dmin_h = f32_to_f16(mmax / 63.0);
        let dmin = f16_to_f32(dmin_h);

        let mut sc = [0u8; 8];
        let mut sm = [0u8; 8];
        for i in 0..8 {
            sc[i] = if super_d > 0.0 {
                (sub_d[i] / super_d).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            sm[i] = if dmin > 0.0 {
                (sub_m[i] / dmin).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        // Header: f16 super-scale, f16 super-min, packed 6-bit codes.
        out.extend_from_slice(&super_dh.to_le_bytes());
        out.extend_from_slice(&dmin_h.to_le_bytes());
        for j in 0..4 {
            out.push((sc[j] & 0x3f) | ((sc[j + 4] & 0x30) << 2));
        }
        for j in 0..4 {
            out.push((sm[j] & 0x3f) | ((sm[j + 4] & 0x30) << 2));
        }
        for j in 4..8 {
            out.push((sc[j] & 0x0f) | ((sm[j] & 0x0f) << 4));
        }

        // Quantized data: four 32-byte groups, each interleaving two
        // sub-blocks — low nibbles use sub-block 2p, high nibbles 2p+1.
        for pair in 0..4 {
            let (i0, i1) = (2 * pair, 2 * pair + 1);
            let (d0, m0) = (super_d * sc[i0] as f32, dmin * sm[i0] as f32);
            let (d1, m1) = (super_d * sc[i1] as f32, dmin * sm[i1] as f32);
            let sub0 = &block[pair * 64..pair * 64 + 32];
            let sub1 = &block[pair * 64 + 32..pair * 64 + 64];
            for j in 0..32 {
                let lo = quant_q4k(sub0[j], d0, m0);
                let hi = quant_q4k(sub1[j], d1, m1);
                out.push(lo | (hi << 4));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_common_scales() {
        for v in [0.0f32, 0.5, 1.0, 2.0, -3.0, 127.0 / 255.0, 1e-4, 1e-7] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                // One f16 subnormal step is 2^-24 ~= 6e-8.
                (back - v).abs() <= v.abs() * 1e-2 + 6.0e-8,
                "f16 roundtrip {v}: {back}"
            );
        }
    }

    #[test]
    fn all_encoders_produce_expected_block_sizes() {
        let values: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect();
        assert_eq!(encode_q8_0(&values).len(), 8 * 34);
        assert_eq!(encode_q4_0(&values).len(), 8 * 18);
        assert_eq!(encode_q4k(&values).len(), 144);
        assert_eq!(encode_mxfp4(&values).len(), 8 * 17);
    }

    #[test]
    fn dequantized_encoded_blocks_stay_close() {
        let values: Vec<f32> = (0..256)
            .map(|i| ((i as f32 * 0.137) - 17.0).sin())
            .collect();
        let check = |data: Vec<u8>, typ: GgufTensorType, tol: f32| {
            let out = dequantize(typ, &data, values.len()).unwrap();
            let err = out
                .iter()
                .zip(&values)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < tol, "{typ:?} max error {err}");
        };
        check(encode_q8_0(&values), GgufTensorType::Q8_0, 0.02);
        check(encode_q4_0(&values), GgufTensorType::Q4_0, 0.15);
        check(encode_q4k(&values), GgufTensorType::Q4K, 0.12);
        check(encode_mxfp4(&values), GgufTensorType::MXFP4, 0.30);
    }
}
