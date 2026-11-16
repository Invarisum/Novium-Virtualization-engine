//! Paged attention with GGUF-correct weight layout and batched linear helpers.

use anyhow::Result;
use novium_virt_kernels::matmul_f32;
use novium_virt_kvcache::PagedKvStore;

#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub embedding_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Tokens that fit in one KV block (set from the store's block size).
    pub kv_tokens_per_block: usize,
}

impl AttentionConfig {
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
    /// f32 K followed by f32 V for one token.
    pub fn kv_token_bytes(&self) -> usize {
        self.kv_dim() * 8
    }
}

pub struct AttentionLayer {
    pub cfg: AttentionConfig,
}

impl AttentionLayer {
    pub fn new(cfg: AttentionConfig) -> Self {
        Self { cfg }
    }

    /// Single-request attention output (no residual). The caller adds the
    /// pre-norm residual: x = x + attention(rms_norm(x)).
    pub fn forward(
        &self,
        hidden: &[f32],
        pos: usize,
        kv_store: &mut PagedKvStore,
        req_id: u64,
        layer: usize,
        q_weight: &[f32],
        k_weight: &[f32],
        v_weight: &[f32],
        o_weight: &[f32],
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let dim = cfg.embedding_dim;
        let kv_dim = cfg.kv_dim();
        let mut q = matvec(hidden, q_weight, dim, dim);
        let mut k = matvec(hidden, k_weight, dim, kv_dim);
        let v = matvec(hidden, v_weight, dim, kv_dim);
        apply_rope(&mut q, cfg.head_dim, pos, cfg.rope_theta);
        apply_rope(&mut k, cfg.head_dim, pos, cfg.rope_theta);
        write_kv(kv_store, req_id, layer, pos, cfg, &k, &v)?;
        let attn = attention_from_kv(&q, kv_store, req_id, layer, pos, cfg)?;
        Ok(matvec(&attn, o_weight, dim, dim))
    }
}

/// Store K and V for one token in the block table.
pub fn write_kv(
    kv_store: &mut PagedKvStore,
    req_id: u64,
    layer: usize,
    pos: usize,
    _cfg: &AttentionConfig,
    k: &[f32],
    v: &[f32],
) -> Result<()> {
    kv_store.put_kv_f32(req_id, layer, pos, k, v)
        .map_err(|e| anyhow::anyhow!("write KV req {} layer {} pos {}: {}", req_id, layer, pos, e))
}

/// RoPE + KV write + attention for already projected Q/K/V vectors.
pub fn apply_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_store: &mut PagedKvStore,
    req_id: u64,
    layer: usize,
    pos: usize,
    cfg: &AttentionConfig,
) -> Result<Vec<f32>> {
    let mut q = q.to_vec();
    let mut k = k.to_vec();
    crate::graph::apply_rope(&mut q, cfg.head_dim, pos, cfg.rope_theta);
    crate::graph::apply_rope(&mut k, cfg.head_dim, pos, cfg.rope_theta);
    write_kv(kv_store, req_id, layer, pos, cfg, &k, v)?;
    attention_from_kv(&q, kv_store, req_id, layer, pos, cfg)
}

/// Multi-head / grouped-query attention over cached K/V for positions 0..=pos.
pub fn attention_from_kv(
    q: &[f32],
    kv_store: &PagedKvStore,
    req_id: u64,
    layer: usize,
    pos: usize,
    cfg: &AttentionConfig,
) -> Result<Vec<f32>> {
    let head_dim = cfg.head_dim;
    let kv_dim = cfg.kv_dim();
    let mut cached = Vec::with_capacity(pos + 1);
    for t in 0..=pos {
        cached.push(kv_store.get_kv_f32(req_id, layer, t, kv_dim));
    }
    let mut out = vec![0.0f32; cfg.embedding_dim];
    for h in 0..cfg.num_heads {
        let kv_head = h % cfg.num_kv_heads;
        let q_start = h * head_dim;
        let kv_head_off = kv_head * head_dim;
        let mut scores = vec![0.0f32; pos + 1];
        for (t, entry) in cached.iter().enumerate() {
            if let Some((k, _)) = entry {
                let mut score = 0.0f32;
                for d in 0..head_dim {
                    score += q[q_start + d] * k[kv_head_off + d];
                }
                scores[t] = score / (head_dim as f32).sqrt();
            }
        }
        let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = scores.iter().map(|&s| (s - max_score).exp()).sum();
        for s in scores.iter_mut() {
            *s = (*s - max_score).exp() / exp_sum.max(f32::MIN_POSITIVE);
        }
        let mut head_out = vec![0.0f32; head_dim];
        for (t, entry) in cached.iter().enumerate() {
            if scores[t] == 0.0 { continue; }
            if let Some((_, v)) = entry {
                for d in 0..head_dim {
                    head_out[d] += scores[t] * v[kv_head_off + d];
                }
            }
        }
        out[q_start..q_start + head_dim].copy_from_slice(&head_out);
    }
    Ok(out)
}

/// Batched linear op: X[b,in_dim] @ W[out_dim,in_dim]^T -> Y[b,out_dim].
pub fn linear_batch(x: &[f32], w: &[f32], y: &mut [f32], batch: usize, in_dim: usize, out_dim: usize) {
    matmul_f32(x, w, y, batch, out_dim, in_dim);
}

/// Batched requests processed through attention (single-request loops, shared KV pool).
#[derive(Debug, Clone)]
pub struct AttentionBatch {
    pub req_ids: Vec<u64>,
    pub pos: Vec<usize>,
    pub hidden_states: Vec<Vec<f32>>,
    pub q_weights: Vec<Vec<f32>>,
    pub k_weights: Vec<Vec<f32>>,
    pub v_weights: Vec<Vec<f32>>,
    pub o_weights: Vec<Vec<f32>>,
    pub layer: usize,
}

impl AttentionBatch {
    pub fn new(
        req_ids: Vec<u64>,
        pos: Vec<usize>,
        hidden_states: Vec<Vec<f32>>,
        q_weights: Vec<Vec<f32>>,
        k_weights: Vec<Vec<f32>>,
        v_weights: Vec<Vec<f32>>,
        o_weights: Vec<Vec<f32>>,
        layer: usize,
    ) -> Self {
        assert!(req_ids.len() == pos.len());
        assert!(req_ids.len() == hidden_states.len());
        assert!(req_ids.len() == q_weights.len());
        assert!(req_ids.len() == k_weights.len());
        assert!(req_ids.len() == v_weights.len());
        assert!(req_ids.len() == o_weights.len());
        Self { req_ids, pos, hidden_states, q_weights, k_weights, v_weights, o_weights, layer }
    }
}

/// Process a batch of requests through attention. The heavy projections are
/// batched by the caller; attention itself iterates requests (variable seq len).
pub fn forward_batch(
    layer: &AttentionLayer,
    batch: &AttentionBatch,
    kv_store: &mut PagedKvStore,
    _q_weight_index: usize,
) -> Result<Vec<Vec<f32>>> {
    let mut results = Vec::with_capacity(batch.req_ids.len());
    for i in 0..batch.req_ids.len() {
        results.push(layer.forward(
            &batch.hidden_states[i],
            batch.pos[i],
            kv_store,
            batch.req_ids[i],
            batch.layer,
            &batch.q_weights[i],
            &batch.k_weights[i],
            &batch.v_weights[i],
            &batch.o_weights[i],
        )?);
    }
    Ok(results)
}

/// GGUF layout: weight is [out_dim, in_dim] row-major -> w[i * in_dim + j].
pub fn matvec(input: &[f32], weight: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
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

pub fn apply_rope(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    for i in (0..head_dim).step_by(2) {
        let freq = theta.powf(-(i as f32) / head_dim as f32);
        let angle = pos as f32 * freq;
        let cos = angle.cos();
        let sin = angle.sin();
        let x0 = x[i];
        let x1 = x[i + 1];
        x[i] = x0 * cos - x1 * sin;
        x[i + 1] = x0 * sin + x1 * cos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_matvec_layout() {
        // weight rows: [1,2] and [3,4] -> y = [1*1+2*2, 1*3+2*4] = [5,11]
        let w = vec![1.0, 2.0, 3.0, 4.0];
        let y = matvec(&[1.0, 2.0], &w, 2, 2);
        assert_eq!(y, vec![5.0, 11.0]);
    }

    #[test]
    fn test_rope() {
        let mut x = vec![1.0, 0.0, 1.0, 0.0];
        apply_rope(&mut x, 4, 1, 10000.0);
        assert_eq!(x.len(), 4);
    }

    #[test]
    fn test_write_and_read_kv() {
        let cfg = AttentionConfig {
            num_heads: 1, num_kv_heads: 1, head_dim: 2, embedding_dim: 2,
            max_seq_len: 16, rope_theta: 10000.0, rms_norm_eps: 1e-5,
            kv_tokens_per_block: 4,
        };
        let mut store = PagedKvStore::new(4, cfg.kv_token_bytes() * 4);
        store.allocate_blocks(1, 0, 1).unwrap();
        write_kv(&mut store, 1, 0, 2, &cfg, &[1.0, 2.0], &[3.0, 4.0]).unwrap();
        let q = vec![1.0, 0.0];
        let out = attention_from_kv(&q, &store, 1, 0, 2, &cfg).unwrap();
        assert_eq!(out.len(), 2);
    }
}
