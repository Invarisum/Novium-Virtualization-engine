//! DeepGEMM-style quantized GEMM kernels.
//!
//! * [`gemm_fp8_blockwise`]: blockwise-scaled E4M3 GEMM. E4M3 uses exponent
//!   bias 7 (finite range up to 448). Scales are stored per square block of
//!   `block_k` rows/columns:
//!     - `a_scales[m_block * num_k_blocks + k_block]` for A `[m, k]`,
//!     - `b_scales[k_block * num_n_blocks + n_block]` for B `[n, k]` (B is
//!       stored row-major as `[n, k]`, i.e. B^T, matching `matmul_f32`).
//!   Each element is decoded to f32, multiplied by its block scale, and the
//!   f32 dot products are accumulated with the AVX2-backed `dot_f32`.
//! * [`gemm_mxfp4`]: MXFP4 GEMM. Each 32-value block is 17 bytes: one E8M0
//!   scale byte (scale = `2^(byte - 127)`) followed by 16 bytes holding two
//!   E2M1 nibbles each (decoded via `dequant_mxfp4`).
//! * [`quantize_fp8_blockwise`] / [`quantize_fp8_matrix`]: helpers to produce
//!   the E4M3 codes and scales consumed by the GEMM.

use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// E4M3 (bias 7) decode / encode
// ---------------------------------------------------------------------------

/// Decode one E4M3 code (1 sign, 4 exponent, 3 mantissa, bias 7) to f32.
///
/// Subnormals use `mant/8 * 2^-6`; exp=15 with mant=7 is NaN (skipped by the
/// quantizer). Largest finite value is 448.
#[inline]
fn decode_e4m3_raw(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((code >> 3) & 0x0F) as i32;
    let mant = ((code & 0x07) as f32) / 8.0;
    if exp == 0 {
        sign * mant * 2f32.powi(-6)
    } else if exp == 15 && ((code & 0x07) == 7) {
        f32::NAN
    } else {
        sign * (1.0 + mant) * 2f32.powi(exp - 7)
    }
}

fn e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for c in 0..=255u16 {
            lut[c as usize] = decode_e4m3_raw(c as u8);
        }
        lut
    })
}

/// Decode an E4M3 code using a cached 256-entry lookup table.
#[inline]
pub fn dequant_e4m3(code: u8) -> f32 {
    e4m3_lut()[code as usize]
}

/// Encode an f32 to the nearest finite E4M3 code.
pub fn quantize_e4m3(x: f32) -> u8 {
    let lut = e4m3_lut();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for c in 0..=255u16 {
        let v = lut[c as usize];
        if !v.is_finite() {
            continue;
        }
        let err = (v - x).abs();
        if err < best_err {
            best_err = err;
            best = c as u8;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Quantization helpers
// ---------------------------------------------------------------------------

/// Quantize one block: scale = amax / 448 (or 1 for an all-zero block), then
/// nearest-E4M3 codes. Writes `codes` and returns the block scale.
fn quantize_block(vals: &[f32], codes: &mut [u8]) -> f32 {
    let amax = vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
    for (i, &v) in vals.iter().enumerate() {
        let q = (v / scale).clamp(-448.0, 448.0);
        codes[i] = quantize_e4m3(q);
    }
    scale
}

/// Flat blockwise E4M3 quantization: every `block_k` consecutive elements
/// share one scale. Returns `(codes, scales)` with
/// `codes.len() == x.len()` and `scales.len() == ceil(len / block_k)`.
///
/// For a row-major matrix with `k` columns (where `block_k` divides `k`) this
/// gives one scale per `(row, k_block)` pair.
pub fn quantize_fp8_blockwise(x: &[f32], block_k: usize) -> (Vec<u8>, Vec<f32>) {
    if block_k == 0 || x.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut codes = vec![0u8; x.len()];
    let mut scales = Vec::with_capacity((x.len() + block_k - 1) / block_k);
    let mut off = 0usize;
    while off < x.len() {
        let n = (x.len() - off).min(block_k);
        let s = quantize_block(&x[off..off + n], &mut codes[off..off + n]);
        scales.push(s);
        off += n;
    }
    (codes, scales)
}

/// 2-D blockwise E4M3 quantization matching [`gemm_fp8_blockwise`]'s scale
/// layout: one scale per `block_k x block_k` tile of the `rows x cols` matrix.
///
/// Returns `(codes [rows*cols], scales [ceil(rows/block_k)*ceil(cols/block_k)])`.
pub fn quantize_fp8_matrix(
    x: &[f32],
    rows: usize,
    cols: usize,
    block_k: usize,
) -> (Vec<u8>, Vec<f32>) {
    if block_k == 0 || rows == 0 || cols == 0 || x.len() < rows * cols {
        return (Vec::new(), Vec::new());
    }
    let num_rb = (rows + block_k - 1) / block_k;
    let num_cb = (cols + block_k - 1) / block_k;
    let mut codes = vec![0u8; rows * cols];
    let mut scales = vec![1.0f32; num_rb * num_cb];

    for mb in 0..num_rb {
        for cb in 0..num_cb {
            let r0 = mb * block_k;
            let r1 = (r0 + block_k).min(rows);
            let c0 = cb * block_k;
            let c1 = (c0 + block_k).min(cols);

            let mut vals = Vec::with_capacity((r1 - r0) * (c1 - c0));
            for r in r0..r1 {
                for c in c0..c1 {
                    vals.push(x[r * cols + c]);
                }
            }
            let mut qc = vec![0u8; vals.len()];
            let s = quantize_block(&vals, &mut qc);
            scales[mb * num_cb + cb] = s;

            let mut p = 0usize;
            for r in r0..r1 {
                for c in c0..c1 {
                    codes[r * cols + c] = qc[p];
                    p += 1;
                }
            }
        }
    }
    (codes, scales)
}

// ---------------------------------------------------------------------------
// GEMMs
// ---------------------------------------------------------------------------

/// Blockwise-scaled FP8 (E4M3) GEMM: `C[m,n] = A[m,k] * B[k,n]`.
///
/// `a_e4m3` is `[m, k]` row-major; `b_e4m3` is `[n, k]` row-major (B^T layout,
/// as in `matmul_f32`). Scales use `block_k` granules along k and either square
/// `block_k x block_k` blocks or finer one-row blocks:
///   * `a_scales`: `[m/block_k, kk/block_k]` (square) or `[row, kk/block_k]`,
///   * `b_scales`: `[n/block_k, kk/block_k]` (square) or `[row, kk/block_k]`.
///     Square B scales group `(k_block, n_block)` blocks but are stored
///     n-block-major, matching [`quantize_fp8_matrix`].
/// The layout is auto-detected from the scale slice lengths, so scales produced
/// by both [`quantize_fp8_blockwise`] and [`quantize_fp8_matrix`] work directly.
/// Elements are dequantized to f32 with their block scale and accumulated in
/// f32 using the AVX2-backed `dot_f32`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_blockwise(
    a_e4m3: &[u8],
    b_e4m3: &[u8],
    a_scales: &[f32],
    b_scales: &[f32],
    m: usize,
    n: usize,
    k: usize,
    block_k: usize,
) -> Vec<f32> {
    if m == 0 || n == 0 || k == 0 || block_k == 0 {
        return Vec::new();
    }
    if a_e4m3.len() < m * k || b_e4m3.len() < n * k {
        return Vec::new();
    }
    let num_mb = (m + block_k - 1) / block_k;
    let num_nb = (n + block_k - 1) / block_k;
    let num_kb = (k + block_k - 1) / block_k;

    // Per-row scales (as emitted by `quantize_fp8_blockwise`) have one scale
    // per (row, k-block); square scales (as emitted by `quantize_fp8_matrix`)
    // share one scale across `block_k` rows. Detect which layout we were given.
    let a_rowwise = a_scales.len() >= m * num_kb;
    let b_rowwise = b_scales.len() >= n * num_kb;
    if a_scales.len() < num_mb * num_kb || b_scales.len() < num_kb * num_nb {
        return Vec::new();
    }

    // Dequantize with scales applied once, then use the fast f32 dot product.
    let mut a_deq = vec![0.0f32; m * k];
    for i in 0..m {
        let mb = if a_rowwise { i } else { i / block_k };
        for kk in 0..k {
            let kb = kk / block_k;
            a_deq[i * k + kk] = dequant_e4m3(a_e4m3[i * k + kk]) * a_scales[mb * num_kb + kb];
        }
    }
    let mut b_deq = vec![0.0f32; n * k];
    for j in 0..n {
        let nb = j / block_k;
        for kk in 0..k {
            let kb = kk / block_k;
            let sidx = if b_rowwise {
                j * num_kb + kb
            } else {
                nb * num_kb + kb
            };
            b_deq[j * k + kk] = dequant_e4m3(b_e4m3[j * k + kk]) * b_scales[sidx];
        }
    }

    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            let mut kb0 = 0usize;
            while kb0 < k {
                let len = (k - kb0).min(block_k);
                acc += crate::dot_f32(
                    &a_deq[i * k + kb0..i * k + kb0 + len],
                    &b_deq[j * k + kb0..j * k + kb0 + len],
                );
                kb0 += len;
            }
            out[i * n + j] = acc;
        }
    }
    out
}

/// Decode one E8M0 scale byte: `scale = 2^(byte - 127)`.
#[inline]
fn mxfp4_scale(byte: u8) -> f32 {
    2f32.powi(byte as i32 - 127)
}

#[inline]
fn decode_mxfp4_row(
    packed: &[u8],
    row: usize,
    num_blocks: usize,
    k: usize,
    out: &mut [f32],
) {
    for kb in 0..num_blocks {
        let base = (row * num_blocks + kb) * 17;
        if base + 1 >= packed.len() {
            break;
        }
        let scale = mxfp4_scale(packed[base]);
        let bytes = &packed[base + 1..];
        let t0 = kb * 32;
        let t1 = (t0 + 32).min(k);
        for t in t0..t1 {
            let p = t - t0;
            if p / 2 >= bytes.len() {
                break;
            }
            let byte = bytes[p / 2];
            let nib = if p % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            out[t] = crate::dequant_mxfp4(nib, scale);
        }
    }
}

/// MXFP4 GEMM: `C[m,n] = A[m,k] * B[k,n]`.
///
/// `a` is `[m, k]` and `b` is `[n, k]` (B^T layout), each stored as packed
/// MXFP4 blocks of 32 values / 17 bytes. The embedded E8M0 scales and E2M1
/// nibbles are decoded to f32 (via `dequant_mxfp4`) and accumulated with the
/// AVX2-backed `dot_f32`.
pub fn gemm_mxfp4(a: &[u8], b: &[u8], m: usize, n: usize, k: usize) -> Vec<f32> {
    if m == 0 || n == 0 || k == 0 {
        return Vec::new();
    }
    let num_blocks = (k + 31) / 32;
    if a.len() < m * num_blocks * 17 || b.len() < n * num_blocks * 17 {
        return Vec::new();
    }

    let mut a_deq = vec![0.0f32; m * k];
    for i in 0..m {
        decode_mxfp4_row(a, i, num_blocks, k, &mut a_deq[i * k..(i + 1) * k]);
    }
    let mut b_deq = vec![0.0f32; n * k];
    for j in 0..n {
        decode_mxfp4_row(b, j, num_blocks, k, &mut b_deq[j * k..(j + 1) * k]);
    }

    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = crate::dot_f32(&a_deq[i * k..(i + 1) * k], &b_deq[j * k..(j + 1) * k]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "index {}: {} vs {} (diff {})",
                i,
                x,
                y,
                (x - y).abs()
            );
        }
    }

    #[test]
    fn test_e4m3_decode_known_values() {
        assert_eq!(dequant_e4m3(0x00), 0.0);
        assert!((dequant_e4m3(0x38) - 1.0).abs() < 1e-6); // exp 7, mant 0
        assert!((dequant_e4m3(0x3C) - 1.5).abs() < 1e-6); // exp 7, mant 4
        assert!((dequant_e4m3(0x7E) - 448.0).abs() < 1e-3); // exp 15, mant 6
        assert!(dequant_e4m3(0xB8) < 0.0); // sign bit
        assert!(dequant_e4m3(0x7F).is_nan());
        assert_eq!(quantize_e4m3(1.0), 0x38);
        assert_eq!(quantize_e4m3(448.0), 0x7E);
    }

    #[test]
    fn test_quantize_fp8_blockwise_roundtrip() {
        let x = pseudo(257, 5);
        let block_k = 8usize;
        let (codes, scales) = quantize_fp8_blockwise(&x, block_k);
        assert_eq!(codes.len(), x.len());
        assert_eq!(scales.len(), (x.len() + block_k - 1) / block_k);
        for (i, &orig) in x.iter().enumerate() {
            let deq = dequant_e4m3(codes[i]) * scales[i / block_k];
            // One half ULP at the top of E4M3 is 16 * scale.
            assert!(
                (deq - orig).abs() <= scales[i / block_k] * 16.0 + 1e-6,
                "index {}: {} vs {}",
                i,
                deq,
                orig
            );
        }
    }

    #[test]
    fn test_fp8_blockwise_gemm_matches_scalar_reference() {
        let (m, n, k, bk) = (16usize, 16usize, 32usize, 8usize);
        let a_f = pseudo(m * k, 11);
        let b_f = pseudo(n * k, 12);
        let (a_q, a_s) = quantize_fp8_matrix(&a_f, m, k, bk);
        let (b_q, b_s) = quantize_fp8_matrix(&b_f, n, k, bk);

        let got = gemm_fp8_blockwise(&a_q, &b_q, &a_s, &b_s, m, n, k, bk);
        let num_kb = (k + bk - 1) / bk;
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mb = i / bk;
                let nb = j / bk;
                let mut acc = 0.0f32;
                for kk in 0..k {
                    let kb = kk / bk;
                    let av = dequant_e4m3(a_q[i * k + kk]) * a_s[mb * num_kb + kb];
                    let bv = dequant_e4m3(b_q[j * k + kk]) * b_s[nb * num_kb + kb];
                    acc += av * bv;
                }
                want[i * n + j] = acc;
            }
        }
        assert_eq!(got.len(), m * n);
        assert_close(&got, &want, 1e-2);
    }

    #[test]
    fn test_fp8_gemm_accepts_flat_quantizer_scales() {
        // Scales produced by the flat `quantize_fp8_blockwise` are consumed
        // directly by the GEMM via scale-layout auto-detection.
        let (m, n, k, bk) = (6usize, 7usize, 24usize, 8usize);
        let a_f = pseudo(m * k, 81);
        let b_f = pseudo(n * k, 82);
        let (a_q, a_s) = quantize_fp8_blockwise(&a_f, bk);
        let (b_q, b_s) = quantize_fp8_blockwise(&b_f, bk);

        let got = gemm_fp8_blockwise(&a_q, &b_q, &a_s, &b_s, m, n, k, bk);
        let num_kb = (k + bk - 1) / bk;
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    let kb = kk / bk;
                    let av = dequant_e4m3(a_q[i * k + kk]) * a_s[i * num_kb + kb];
                    let bv = dequant_e4m3(b_q[j * k + kk]) * b_s[j * num_kb + kb];
                    acc += av * bv;
                }
                want[i * n + j] = acc;
            }
        }
        assert_close(&got, &want, 1e-2);
    }

    #[test]
    fn test_fp8_blockwise_gemm_edge_guards() {
        assert!(gemm_fp8_blockwise(&[], &[], &[], &[], 0, 4, 4, 8).is_empty());
        assert!(gemm_fp8_blockwise(&[0u8; 16], &[0u8; 16], &[], &[], 4, 4, 4, 0).is_empty());
        assert!(gemm_fp8_blockwise(&[0u8; 16], &[0u8; 16], &[], &[], 4, 4, 4, 8).is_empty());
    }

    /// Build packed MXFP4 matrices from random nibbles / E8M0 scales and also
    /// return the decoded f32 reference matrix.
    fn make_mxfp4(rows: usize, cols: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
        let num_blocks = (cols + 31) / 32;
        let mut packed = vec![0u8; rows * num_blocks * 17];
        let mut decoded = vec![0.0f32; rows * cols];
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        };
        for r in 0..rows {
            for kb in 0..num_blocks {
                let base = (r * num_blocks + kb) * 17;
                let sb = (120 + (next() % 16)) as u8;
                packed[base] = sb;
                let scale = mxfp4_scale(sb);
                for p in 0..16usize {
                    let mut byte = 0u8;
                    for half in 0..2usize {
                        let nib = (next() % 16) as u8;
                        if half == 0 {
                            byte |= nib;
                        } else {
                            byte |= nib << 4;
                        }
                        let t = kb * 32 + p * 2 + half;
                        if t < cols {
                            decoded[r * cols + t] = crate::dequant_mxfp4(nib, scale);
                        }
                    }
                    packed[base + 1 + p] = byte;
                }
            }
        }
        (packed, decoded)
    }

    #[test]
    fn test_mxfp4_gemm_matches_decoded_reference() {
        let (m, n, k) = (8usize, 8usize, 64usize);
        let (a_packed, a_dec) = make_mxfp4(m, k, 71);
        let (b_packed, b_dec) = make_mxfp4(n, k, 72);

        let got = gemm_mxfp4(&a_packed, &b_packed, m, n, k);
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] = crate::dot_f32(&a_dec[i * k..(i + 1) * k], &b_dec[j * k..(j + 1) * k]);
            }
        }
        assert_close(&got, &want, 1e-3);
    }

    #[test]
    fn test_mxfp4_gemm_edge_guards() {
        assert!(gemm_mxfp4(&[], &[], 0, 4, 32).is_empty());
        assert_eq!(gemm_mxfp4(&[0u8; 17], &[0u8; 17], 1, 1, 32).len(), 1);
    }
}
