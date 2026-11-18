//! Lightweight dynamic graph fusion for transformer inference.
//!
//! Adjacent RMSNorm -> projection and SiLU -> multiply ops are folded into a
//! single pass so their intermediate buffers are never materialized. This
//! reduces both allocations and memory traffic while staying mathematically
//! identical to the unfused two-step reference (`rms_norm` followed by
//! `matvec`).

/// Summary of the fusion opportunities found in one (or more) layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FusionPlan {
    pub fused_norm_proj: usize,
    pub fused_swiglu: usize,
    pub saved_buffers: usize,
    pub saved_bytes: usize,
}

impl FusionPlan {
    pub fn new() -> Self {
        Self::default()
    }

    /// Human-readable summary containing every counter (useful for logs and
    /// for asserting that a plan actually fuses something).
    pub fn describe(&self) -> String {
        format!(
            "FusionPlan {{ fused_norm_proj: {}, fused_swiglu: {}, saved_buffers: {}, saved_bytes: {} }}",
            self.fused_norm_proj, self.fused_swiglu, self.saved_buffers, self.saved_bytes
        )
    }
}

/// Count the fusable groups in a single transformer layer and estimate the
/// intermediate buffers / bytes that fusion avoids.
///
/// * `attn_norm -> q/k/v` contributes three norm+projection fusions.
/// * `ffn_norm -> gate/up` (plus the router for MoE) contributes the FFN-side
///   norm+projection fusions.
/// * `swiglu(gate, up) -> down` contributes one SwiGLU fusion.
///
/// Every norm+projection fusion avoids one `dim`-wide normalized vector and
/// every SwiGLU fusion avoids one `intermediate`-wide hidden vector.
pub fn plan_layer(
    has_attention: bool,
    has_moe: bool,
    dim: usize,
    intermediate: usize,
) -> FusionPlan {
    let mut plan = FusionPlan::new();

    if has_attention {
        plan.fused_norm_proj += 3; // q, k, v share the attention-normalized input
    }

    if has_moe {
        plan.fused_norm_proj += 3; // router + gate + up from ffn_norm
    } else {
        plan.fused_norm_proj += 2; // gate + up from ffn_norm
    }

    // Dense FFN and each MoE expert both end with SwiGLU followed by `down`.
    plan.fused_swiglu += 1;

    plan.saved_buffers = plan.fused_norm_proj.saturating_add(plan.fused_swiglu);
    plan.saved_bytes = plan
        .fused_norm_proj
        .saturating_mul(dim)
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(
            plan.fused_swiglu
                .saturating_mul(intermediate)
                .saturating_mul(std::mem::size_of::<f32>()),
        );
    plan
}

/// RMS scale `1 / sqrt(mean(x^2) + eps)` matching `rmsnorm_inplace` semantics.
/// Uses the same `dot_f32` sum-of-squares so the fused result stays bit-close
/// to the unfused path. Degenerate inputs yield a zero scale instead of NaN.
#[inline]
fn rms_inv(input: &[f32], eps: f32) -> f32 {
    if input.is_empty() {
        return 0.0;
    }
    let ss = novium_virt_kernels::dot_f32(input, input);
    let denom = ss / input.len() as f32 + eps;
    if denom > 0.0 && denom.is_finite() {
        1.0 / denom.sqrt()
    } else {
        0.0
    }
}

/// Safely select `len` elements starting at `offset`, clamping to the slice.
#[inline]
fn slice_at(data: &[f32], offset: usize, len: usize) -> &[f32] {
    if offset >= data.len() || len == 0 {
        return &[];
    }
    let end = offset.saturating_add(len).min(data.len());
    &data[offset..end]
}

/// Fused `matvec(rms_norm(input, norm_weight, eps), mat, in_dim, out_dim)`.
///
/// The normalized values `input[j] * inv * weight[j]` are computed on the fly
/// and accumulated straight into the output; no separate normalized vector is
/// allocated. Short inputs / weights / matrices are treated as zero-filled.
pub fn fused_norm_matvec(
    input: &[f32],
    norm_weight: &[f32],
    mat: &[f32],
    eps: f32,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    if out_dim == 0 || in_dim == 0 {
        return out;
    }
    let inv = rms_inv(input, eps);

    for i in 0..out_dim {
        let row_off = i * in_dim;
        let mut acc = 0.0f32;
        for j in 0..in_dim {
            let xv = input.get(j).copied().unwrap_or(0.0);
            let w = norm_weight.get(j).copied().unwrap_or(1.0);
            // Same multiplication order as rmsnorm_inplace: (x * inv) * w.
            let nv = (xv * inv) * w;
            let mv = mat.get(row_off + j).copied().unwrap_or(0.0);
            acc += nv * mv;
        }
        out[i] = acc;
    }
    out
}

/// Batched fused RMSNorm -> projection. `x` holds `rows` consecutive vectors
/// of length `in_dim`; each row gets its own RMS scale and the whole result is
/// a single `rows * out_dim` allocation.
pub fn fused_norm_matvec_batch(
    x: &[f32],
    norm_weight: &[f32],
    mat: &[f32],
    eps: f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows.saturating_mul(out_dim)];
    if rows == 0 || in_dim == 0 || out_dim == 0 {
        return out;
    }

    for r in 0..rows {
        let row = slice_at(x, r * in_dim, in_dim);
        let inv = rms_inv(row, eps);
        let out_row = r * out_dim;
        for i in 0..out_dim {
            let mat_off = i * in_dim;
            let mut acc = 0.0f32;
            for j in 0..in_dim {
                let xv = row.get(j).copied().unwrap_or(0.0);
                let w = norm_weight.get(j).copied().unwrap_or(1.0);
                let nv = (xv * inv) * w;
                let mv = mat.get(mat_off + j).copied().unwrap_or(0.0);
                acc += nv * mv;
            }
            out[out_row + i] = acc;
        }
    }
    out
}

/// In-place residual add `x += delta` (truncated to the shorter slice).
pub fn fused_residual(x: &mut [f32], delta: &[f32]) {
    let n = x.len().min(delta.len());
    for i in 0..n {
        x[i] += delta[i];
    }
}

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
                "index {}: fused={} unfused={} diff={}",
                i,
                x,
                y,
                (x - y).abs()
            );
        }
    }

    fn matvec(input: &[f32], weight: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; out_dim];
        for i in 0..out_dim {
            let row = &weight[i * in_dim..(i + 1) * in_dim];
            let mut acc = 0.0f32;
            for j in 0..in_dim {
                acc += input[j] * row[j];
            }
            out[i] = acc;
        }
        out
    }

    fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let mut out = input.to_vec();
        novium_virt_kernels::rmsnorm_inplace(&mut out, weight, eps);
        out
    }

    #[test]
    fn fused_norm_matvec_matches_two_step() {
        for &dim in &[1usize, 4, 7, 16, 33, 64] {
            let out_dim = dim + 3;
            let x = pseudo(dim, 101 + dim as u32);
            let w = pseudo(dim, 201 + dim as u32);
            let mat = pseudo(dim * out_dim, 301 + dim as u32);
            let eps = 1e-5;

            let want = matvec(&rms_norm(&x, &w, eps), &mat, dim, out_dim);
            let got = fused_norm_matvec(&x, &w, &mat, eps, dim, out_dim);
            assert_close(&got, &want, 1e-4);
        }
    }

    #[test]
    fn fused_norm_matvec_zero_vector_and_zero_dims() {
        // Zero vector: norm is finite with eps > 0, so the output is zeros.
        let dim = 8usize;
        let out_dim = 5usize;
        let x = vec![0.0f32; dim];
        let w = pseudo(dim, 7);
        let mat = pseudo(dim * out_dim, 9);
        let want = matvec(&rms_norm(&x, &w, 1e-6), &mat, dim, out_dim);
        let got = fused_norm_matvec(&x, &w, &mat, 1e-6, dim, out_dim);
        assert_close(&got, &want, 1e-5);

        // Zero dims produce empty / zeroed outputs without panicking.
        assert!(fused_norm_matvec(&x, &w, &mat, 1e-6, 0, out_dim)
            .iter()
            .all(|&v| v == 0.0));
        assert!(fused_norm_matvec(&x, &w, &mat, 1e-6, dim, 0).is_empty());

        // Short weights default to 1.0, matching rmsnorm_inplace.
        let short_w = &w[..dim / 2];
        let want = matvec(&rms_norm(&x, short_w, 1e-6), &mat, dim, out_dim);
        let got = fused_norm_matvec(&x, short_w, &mat, 1e-6, dim, out_dim);
        assert_close(&got, &want, 1e-5);
    }

    #[test]
    fn batched_matches_per_row_unfused() {
        let (rows, in_dim, out_dim) = (4usize, 9usize, 6usize);
        let x = pseudo(rows * in_dim, 55);
        let w = pseudo(in_dim, 56);
        let mat = pseudo(in_dim * out_dim, 57);
        let eps = 1e-5;

        let got = fused_norm_matvec_batch(&x, &w, &mat, eps, rows, in_dim, out_dim);
        let mut want = Vec::with_capacity(rows * out_dim);
        for r in 0..rows {
            let normalized = rms_norm(&x[r * in_dim..(r + 1) * in_dim], &w, eps);
            want.extend(matvec(&normalized, &mat, in_dim, out_dim));
        }
        assert_close(&got, &want, 1e-4);
    }

    #[test]
    fn fused_residual_adds_in_place() {
        let mut x = vec![1.0f32, 2.0, 3.0];
        fused_residual(&mut x, &[10.0, 20.0]);
        assert_close(&x, &[11.0, 22.0, 3.0], 1e-6);
    }

    #[test]
    fn plan_layer_counts_and_describe() {
        let dense = plan_layer(true, false, 512, 2048);
        let moe = plan_layer(true, true, 512, 2048);
        assert!(dense.fused_norm_proj > 0);
        assert!(dense.fused_swiglu > 0);
        assert!(dense.saved_buffers > 0);
        assert!(dense.saved_bytes > 0);
        assert!(moe.fused_norm_proj >= dense.fused_norm_proj);

        let desc = moe.describe();
        assert!(desc.contains(&moe.fused_norm_proj.to_string()));
        assert!(desc.contains(&moe.fused_swiglu.to_string()));
        assert!(desc.contains(&moe.saved_buffers.to_string()));
        assert!(desc.contains(&moe.saved_bytes.to_string()));
    }
}
