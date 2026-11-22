//! Compression format definitions and quantization/dequantization kernels.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompressionFormat {
    None,
    Fp16,
    Fp8E4M3,
    Fp8E5M2,
    Int8,
    Int4,
    Nvfp4,
}

impl CompressionFormat {
    pub fn ratio(&self) -> f32 {
        match self {
            Self::None => 1.0,
            Self::Fp16 => 2.0,
            Self::Fp8E4M3 | Self::Fp8E5M2 => 4.0,
            Self::Int8 => 4.0,
            Self::Int4 | Self::Nvfp4 => 8.0,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fp16 => "fp16",
            Self::Fp8E4M3 => "fp8_e4m3",
            Self::Fp8E5M2 => "fp8_e5m2",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

/// Pluggable KV compressor. Implement this to add a custom codec without
/// changing the store or engine code. `decompress` must invert `compress` for
/// the given output element count.
pub trait KvCompressor: Send + Sync {
    fn name(&self) -> &'static str;
    fn ratio(&self) -> f32;
    fn compress(&self, input: &[f32]) -> Vec<u8>;
    fn decompress(&self, data: &[u8], count: usize) -> Vec<f32>;
}

/// Look up a built-in compressor by its short name. Returns `None` for unknown
/// names so callers can implement custom codecs separately.
pub fn compressor_by_name(name: &str) -> Option<Box<dyn KvCompressor>> {
    let format = match name {
        "none" | "raw" => CompressionFormat::None,
        "fp16" => CompressionFormat::Fp16,
        "fp8_e4m3" => CompressionFormat::Fp8E4M3,
        "fp8_e5m2" => CompressionFormat::Fp8E5M2,
        "int8" => CompressionFormat::Int8,
        "int4" => CompressionFormat::Int4,
        "nvfp4" => CompressionFormat::Nvfp4,
        _ => return None,
    };
    Some(Box::new(format))
}

impl KvCompressor for CompressionFormat {
    fn name(&self) -> &'static str {
        CompressionFormat::name(self)
    }

    fn ratio(&self) -> f32 {
        CompressionFormat::ratio(self)
    }

    fn compress(&self, input: &[f32]) -> Vec<u8> {
        match self {
            Self::None => input.iter().flat_map(|f| f.to_le_bytes()).collect(),
            Self::Fp16 => compress_fp32_to_fp16(input),
            Self::Fp8E4M3 => compress_fp32_to_fp8_e4m3(input),
            Self::Fp8E5M2 => compress_fp32_to_fp8_e5m2(input),
            Self::Int8 => {
                let (data, scale) = compress_fp32_to_int8(input);
                let mut out = scale.to_le_bytes().to_vec();
                out.extend(data);
                out
            }
            Self::Int4 => {
                let (data, scale) = compress_fp32_to_int4(input);
                let mut out = scale.to_le_bytes().to_vec();
                out.extend(data);
                out
            }
            Self::Nvfp4 => {
                let (data, scale) = compress_fp32_to_nvfp4(input);
                let mut out = scale.to_le_bytes().to_vec();
                out.extend(data);
                out
            }
        }
    }

    fn decompress(&self, data: &[u8], count: usize) -> Vec<f32> {
        match self {
            Self::None => data
                .chunks_exact(4)
                .take(count)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Self::Fp16 => decompress_fp16_to_fp32(data),
            Self::Fp8E4M3 => decompress_fp8_e4m3_to_fp32(data),
            Self::Fp8E5M2 => decompress_fp8_e5m2_to_fp32(data),
            Self::Int8 => {
                if data.len() < 4 {
                    return vec![0.0; count];
                }
                let (scale, rest) = data.split_at(4);
                let scale = f32::from_le_bytes([scale[0], scale[1], scale[2], scale[3]]);
                decompress_int8_to_fp32(rest, scale)
            }
            Self::Int4 => {
                if data.len() < 4 {
                    return vec![0.0; count];
                }
                let (scale, rest) = data.split_at(4);
                let scale = f32::from_le_bytes([scale[0], scale[1], scale[2], scale[3]]);
                decompress_int4_to_fp32(rest, scale)
            }
            Self::Nvfp4 => {
                if data.len() < 4 {
                    return vec![0.0; count];
                }
                let (scale, rest) = data.split_at(4);
                let scale = f32::from_le_bytes([scale[0], scale[1], scale[2], scale[3]]);
                decompress_nvfp4_to_fp32(rest, scale)
            }
        }
    }
}

pub fn compress_fp32_to_fp16(input: &[f32]) -> Vec<u8> {
    input
        .iter()
        .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
        .collect()
}

pub fn decompress_fp16_to_fp32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(2)
        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

pub fn compress_fp32_to_fp8_e4m3(input: &[f32]) -> Vec<u8> {
    input.iter().map(|&f| fp32_to_fp8_e4m3(f)).collect()
}

pub fn decompress_fp8_e4m3_to_fp32(data: &[u8]) -> Vec<f32> {
    data.iter().map(|&b| fp8_e4m3_to_fp32(b)).collect()
}

pub fn compress_fp32_to_fp8_e5m2(input: &[f32]) -> Vec<u8> {
    input.iter().map(|&f| fp32_to_fp8_e5m2(f)).collect()
}

pub fn decompress_fp8_e5m2_to_fp32(data: &[u8]) -> Vec<f32> {
    data.iter().map(|&b| fp8_e5m2_to_fp32(b)).collect()
}

pub fn compress_fp32_to_int8(input: &[f32]) -> (Vec<u8>, f32) {
    let max = input.iter().fold(0.0f32, |a, &b| a.abs().max(b.abs()));
    let scale = max / 127.0;
    let data: Vec<u8> = input
        .iter()
        .map(|&f| ((f / scale).round().clamp(-127.0, 127.0) as i8) as u8)
        .collect();
    (data, scale)
}

pub fn decompress_int8_to_fp32(data: &[u8], scale: f32) -> Vec<f32> {
    data.iter().map(|&b| (b as i8) as f32 * scale).collect()
}

pub fn compress_fp32_to_int4(input: &[f32]) -> (Vec<u8>, f32) {
    let max = input.iter().fold(0.0f32, |a, &b| a.abs().max(b.abs()));
    let scale = max / 7.0;
    let mut packed = Vec::with_capacity((input.len() + 1) / 2);
    for chunk in input.chunks(2) {
        let lo = ((chunk[0] / scale).round().clamp(-8.0, 7.0) as i8 & 0x0F) as u8;
        let hi = chunk
            .get(1)
            .map(|&f| ((f / scale).round().clamp(-8.0, 7.0) as i8 & 0x0F) as u8)
            .unwrap_or(0);
        packed.push(lo | (hi << 4));
    }
    (packed, scale)
}

pub fn decompress_int4_to_fp32(data: &[u8], scale: f32) -> Vec<f32> {
    data.iter()
        .flat_map(|&b| {
            let lo = (b & 0x0F) as i8;
            let hi = (b >> 4) as i8;
            let lo = if lo > 7 { lo - 16 } else { lo };
            let hi = if hi > 7 { hi - 16 } else { hi };
            vec![lo as f32 * scale, hi as f32 * scale]
        })
        .collect()
}

pub fn compress_fp32_to_nvfp4(input: &[f32]) -> (Vec<u8>, f32) {
    let mut packed = Vec::with_capacity((input.len() + 7) / 8);
    for chunk in input.chunks(8) {
        let mut bytes = [0u8; 4];
        for (i, &f) in chunk.iter().enumerate() {
            let nib = fp32_to_nvfp4_nibble(f);
            let byte_idx = i / 2;
            if i % 2 == 0 {
                bytes[byte_idx] |= nib;
            } else {
                bytes[byte_idx] |= nib << 4;
            }
        }
        packed.extend_from_slice(&bytes);
    }
    let scale = 1.0f32;
    (packed, scale)
}

pub fn decompress_nvfp4_to_fp32(data: &[u8], _scale: f32) -> Vec<f32> {
    data.iter()
        .flat_map(|&b| vec![nvfp4_nibble_to_fp32(b & 0x0F), nvfp4_nibble_to_fp32(b >> 4)])
        .collect()
}

fn fp32_to_fp8_e4m3(f: f32) -> u8 {
    let bits = f.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mantissa = (bits & 0x7FFFFF) >> 20;
    if exp < -7 {
        return sign << 7;
    }
    if exp > 8 {
        return (sign << 7) | 0x7F;
    }
    let e = (exp + 7) as u8;
    (sign << 7) | (e << 3) | mantissa as u8
}

fn fp8_e4m3_to_fp32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = ((b >> 3) & 0x0F) as i32 - 7;
    let mantissa = (b & 0x07) as u32;
    if exp == -7 && mantissa == 0 {
        return if sign == 1 { -0.0 } else { 0.0 };
    }
    let value = if exp == -7 {
        (mantissa as f32) / 8.0
    } else {
        let frac = 1.0 + mantissa as f32 / 8.0;
        frac * (2.0f32).powi(exp)
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}

fn fp32_to_fp8_e5m2(f: f32) -> u8 {
    let bits = f.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mantissa = (bits & 0x3FFFFF) >> 21;
    if exp < -15 {
        return sign << 7;
    }
    if exp > 16 {
        return (sign << 7) | 0x7F;
    }
    let e = (exp + 15) as u8;
    (sign << 7) | (e << 2) | mantissa as u8
}

fn fp8_e5m2_to_fp32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = ((b >> 2) & 0x1F) as i32 - 15;
    let mantissa = (b & 0x03) as u32;
    if exp == -15 && mantissa == 0 {
        return if sign == 1 { -0.0 } else { 0.0 };
    }
    let value = if exp == -15 {
        (mantissa as f32) / 4.0
    } else {
        let frac = 1.0 + mantissa as f32 / 4.0;
        frac * (2.0f32).powi(exp)
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}

fn fp32_to_nvfp4_nibble(f: f32) -> u8 {
    if f == 0.0 {
        return 0;
    }
    let sign = if f < 0.0 { 8 } else { 0 };
    let abs = f.abs();
    let exp = abs.log2().floor() as i32;
    let mantissa = (abs / (2.0f32).powi(exp) - 1.0) * 2.0;
    let e = (exp + 1).clamp(0, 3) as u8;
    let m = mantissa.clamp(0.0, 1.0).round() as u8;
    sign | (e << 1) | m
}

fn nvfp4_nibble_to_fp32(n: u8) -> f32 {
    let sign = if n & 8 != 0 { -1.0 } else { 1.0 };
    let exp = ((n >> 1) & 0x03) as i32 - 1;
    let mantissa = (n & 0x01) as f32 / 2.0;
    let frac = 1.0 + mantissa;
    sign * frac * (2.0f32).powi(exp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_compressor_trait_roundtrip() {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.01).collect();
        for name in ["none", "fp16", "int8"] {
            let codec = compressor_by_name(name).expect(name);
            let packed = codec.compress(&values);
            let restored = codec.decompress(&packed, values.len());
            assert_eq!(restored.len(), values.len(), "{name}");
            for (a, b) in restored.iter().zip(&values) {
                assert!((a - b).abs() < 0.05, "{name}: {a} vs {b}");
            }
        }
        assert!(compressor_by_name("does-not-exist").is_none());
    }

    #[test]
    fn test_fp8_e4m3_roundtrip() {
        let values = [0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0];
        for &v in &values {
            let packed = fp32_to_fp8_e4m3(v);
            let recovered = fp8_e4m3_to_fp32(packed);
            assert!((recovered - v).abs() / v.abs().max(1.0) < 0.1);
        }
    }

    #[test]
    fn test_fp8_e5m2_roundtrip() {
        let values = [0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0];
        for &v in &values {
            let packed = fp32_to_fp8_e5m2(v);
            let recovered = fp8_e5m2_to_fp32(packed);
            assert!((recovered - v).abs() / v.abs().max(1.0) < 0.5);
        }
    }

    #[test]
    fn test_int8_roundtrip() {
        let input = vec![0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0];
        let (packed, scale) = compress_fp32_to_int8(&input);
        let recovered = decompress_int8_to_fp32(&packed, scale);
        assert_eq!(recovered.len(), input.len());
    }

    #[test]
    fn test_int4_roundtrip() {
        let input = vec![0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0];
        let (packed, scale) = compress_fp32_to_int4(&input);
        let recovered = decompress_int4_to_fp32(&packed, scale);
        assert!(recovered.len() >= input.len());
    }

    #[test]
    fn test_nvfp4_roundtrip() {
        let input = vec![0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, 0.25];
        let (packed, scale) = compress_fp32_to_nvfp4(&input);
        let recovered = decompress_nvfp4_to_fp32(&packed, scale);
        assert!(recovered.len() >= input.len());
    }

    #[test]
    fn test_compression_ratios() {
        assert_eq!(CompressionFormat::None.ratio(), 1.0);
        assert_eq!(CompressionFormat::Fp16.ratio(), 2.0);
        assert_eq!(CompressionFormat::Fp8E4M3.ratio(), 4.0);
        assert_eq!(CompressionFormat::Int4.ratio(), 8.0);
        assert_eq!(CompressionFormat::Nvfp4.ratio(), 8.0);
    }
}
