//! Paged attention with GGUF-correct weight layout and batched linear helpers.

use anyhow::Result;
use novium_virt_kvcache::PagedKvStore;

#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub embedding_dim: usize,
    /// Query dimension = num_heads * head_dim (can exceed embedding_dim).
    pub q_dim: usize,
    /// Qwen-style half-split RoPE vs Llama-style adjacent-pair RoPE.
    pub rope_half_split: bool,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Tokens that fit in one KV block (set from the store's block size).
    pub kv_tokens_per_block: usize,
    /// CSA: number of KV blocks selected per query (0 = dense flash attention).
    pub sparse_top_k: usize,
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
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim();
        let mut q = matvec(hidden, q_weight, dim, q_dim);
        let mut k = matvec(hidden, k_weight, dim, kv_dim);
        let v = matvec(hidden, v_weight, dim, kv_dim);
        rope_for(&mut q, cfg, pos);
        rope_for(&mut k, cfg, pos);
        write_kv(kv_store, req_id, layer, pos, cfg, &k, &v)?;
        let attn = attention_from_kv(&q, kv_store, req_id, layer, pos, cfg)?;
        Ok(matvec(&attn, o_weight, q_dim, dim))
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
    kv_store
        .put_kv_f32(req_id, layer, pos, k, v)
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

/// Multi-head / grouped-query attention over already-gathered K/V pages.
///
/// `k_pages` / `v_pages` are dense `[tokens, kv_dim]` row-major buffers and
/// `table` is the block table expected by the paged kernels. Callers that
/// already gathered the KV cache (e.g. the GPU bridge) can use this directly
/// instead of re-gathering through [`attention_from_kv`].
pub fn attention_from_pages(
    q: &[f32],
    k_pages: &[f32],
    v_pages: &[f32],
    table: &[usize],
    cfg: &AttentionConfig,
    pos: usize,
) -> Result<Vec<f32>> {
    let head_dim = cfg.head_dim;
    let kv_dim = cfg.kv_dim();
    let tpb = cfg.kv_tokens_per_block.max(1);
    if cfg.sparse_top_k > 0 {
        return Ok(novium_virt_kernels::sparse::sparse_attention_decode(
            q,
            k_pages,
            v_pages,
            table,
            tpb,
            kv_dim,
            head_dim,
            cfg.num_heads,
            cfg.num_kv_heads,
            pos,
            cfg.sparse_top_k,
            1.0 / (head_dim as f32).sqrt(),
        ));
    }
    Ok(novium_virt_kernels::paged_attention_decode(
        q,
        k_pages,
        v_pages,
        table,
        tpb,
        kv_dim,
        head_dim,
        cfg.num_heads,
        cfg.num_kv_heads,
        pos,
        1.0 / (head_dim as f32).sqrt(),
    ))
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
    let kv_dim = cfg.kv_dim();
    let tpb = cfg.kv_tokens_per_block.max(1);
    let tokens = pos + 1;
    let mut kmat = vec![0.0f32; tokens * kv_dim];
    let mut vmat = vec![0.0f32; tokens * kv_dim];
    for t in 0..tokens {
        if let Some((k, v)) = kv_store.get_kv_f32(req_id, layer, t, kv_dim) {
            kmat[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&k[..kv_dim.min(k.len())]);
            vmat[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&v[..kv_dim.min(v.len())]);
        }
    }
    let table: Vec<usize> = (0..=(tokens / tpb)).collect();
    attention_from_pages(q, &kmat, &vmat, &table, cfg, pos)
}

/// Batched linear op with GGUF weight layout `[out_dim, in_dim]` row-major:
/// flat index for output `i`, input `j` is `i * in_dim + j` (same as `matvec`).
pub fn linear_batch(
    x: &[f32],
    w: &[f32],
    y: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    priority: i32,
) {
    if in_dim == 0 || out_dim == 0 || w.len() < in_dim * out_dim || x.len() < batch * in_dim {
        y.fill(0.0);
        return;
    }
    // matmul_f32 uses the AVX2+FMA dot kernel; shard output rows over the
    // worker pool so prefill projections scale with core count.
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);
    novium_virt_kernels::matmul_f32_parallel(x, w, y, batch, out_dim, in_dim, threads, priority);
}

/// Batched linear op over f16 weights `[out_dim, in_dim]`. Halves weight
/// traffic versus `linear_batch`; used by batch decode once the f16 cache is
/// warm. Result is written to `y [batch, out_dim]`.
pub fn linear_batch_f16(
    x: &[f32],
    w: &[u16],
    y: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    threads: usize,
    priority: i32,
) {
    if in_dim == 0 || out_dim == 0 || w.len() < in_dim * out_dim || x.len() < batch * in_dim {
        y.fill(0.0);
        return;
    }
    let x_ptr = novium_virt_kernels::parallel::SendConstPtr::new(x.as_ptr());
    let w_ptr = novium_virt_kernels::parallel::SendConstPtr::new(w.as_ptr());
    let y_ptr = novium_virt_kernels::parallel::SendPtr::new(y.as_mut_ptr());
    let simd = is_x86_f16c();
    let mut jobs = Vec::with_capacity(threads.max(1));
    for t in 0..threads.max(1) {
        let start = t * out_dim / threads.max(1);
        let end = (t + 1) * out_dim / threads.max(1);
        if start >= end {
            continue;
        }
        let xp = x_ptr;
        let wp = w_ptr;
        let yp = y_ptr;
        jobs.push(move || {
            let inputs = unsafe { std::slice::from_raw_parts(xp.get(), batch * in_dim) };
            let weights = unsafe { std::slice::from_raw_parts(wp.get(), out_dim * in_dim) };
            let out = unsafe { std::slice::from_raw_parts_mut(yp.get(), batch * out_dim) };
            let mut row = vec![0.0f32; in_dim];
            for j in start..end {
                let wrow = &weights[j * in_dim..(j + 1) * in_dim];
                if simd {
                    for (k, chunk) in wrow.chunks_exact(8).enumerate() {
                        let v = unsafe {
                            std::arch::x86_64::_mm256_cvtph_ps(std::arch::x86_64::_mm_loadu_si128(
                                chunk.as_ptr() as *const _,
                            ))
                        };
                        let mut buf = [0.0f32; 8];
                        unsafe { std::arch::x86_64::_mm256_storeu_ps(buf.as_mut_ptr(), v) };
                        row[k * 8..k * 8 + 8].copy_from_slice(&buf);
                    }
                    for k in (wrow.len() / 8) * 8..wrow.len() {
                        row[k] = crate::model::quant::f16_to_f32(wrow[k]);
                    }
                } else {
                    for (k, &v) in wrow.iter().enumerate() {
                        row[k] = crate::model::quant::f16_to_f32(v);
                    }
                }
                for i in 0..batch {
                    out[i * out_dim + j] =
                        novium_virt_kernels::dot_f32(&inputs[i * in_dim..(i + 1) * in_dim], &row);
                }
            }
        });
    }
    novium_virt_kernels::parallel::parallel_run(threads, priority, jobs);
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
        Self {
            req_ids,
            pos,
            hidden_states,
            q_weights,
            k_weights,
            v_weights,
            o_weights,
            layer,
        }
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
        // dot_f32 dispatches to AVX2+FMA on x86_64; the previous scalar loop
        // could not be auto-vectorized because of strict FP reduction rules.
        out[i] = novium_virt_kernels::dot_f32(input, row);
    }
    out
}

/// Row-sharded matvec over an f32 weight. Output rows are independent, so each
/// worker dots a disjoint row range and writes into its own slice — no reduce.
pub fn matvec_parallel(
    input: &[f32],
    weight: &[f32],
    in_dim: usize,
    out_dim: usize,
    threads: usize,
) -> Vec<f32> {
    if threads <= 1 || in_dim == 0 || out_dim == 0 || weight.len() < in_dim * out_dim {
        return matvec(input, weight, in_dim, out_dim);
    }
    let mut out = vec![0.0f32; out_dim];
    let chunk = (out_dim + threads - 1) / threads;
    let out_ptr = out.as_mut_ptr();
    let w_ptr = weight.as_ptr();
    let x_ptr = input.as_ptr();
    let mut jobs = Vec::with_capacity(threads);
    for t in 0..threads {
        let start = t * chunk;
        let end = (start + chunk).min(out_dim);
        if start >= end {
            break;
        }
        let rows = end - start;
        let out_p = novium_virt_kernels::parallel::SendPtr::new(unsafe { out_ptr.add(start) });
        let w_p =
            novium_virt_kernels::parallel::SendConstPtr::new(unsafe { w_ptr.add(start * in_dim) });
        let x_p = novium_virt_kernels::parallel::SendConstPtr::new(x_ptr);
        jobs.push(move || {
            // SAFETY: rows are disjoint and the pool is joined before return.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_p.get(), rows) };
            let src = unsafe { std::slice::from_raw_parts(w_p.get(), rows * in_dim) };
            let x = unsafe { std::slice::from_raw_parts(x_p.get(), in_dim) };
            for (i, row) in src.chunks_exact(in_dim).enumerate() {
                dst[i] = novium_virt_kernels::dot_f32(x, row);
            }
        });
    }
    novium_virt_kernels::parallel::parallel_run(threads, 0, jobs);
    out
}

/// Row-sharded matvec over f16 weights (2 bytes/element): halves per-token
/// weight traffic versus the f32 cache. Uses AVX2 + F16C when available.
pub fn matvec_parallel_f16(
    input: &[f32],
    weight: &[u16],
    in_dim: usize,
    out_dim: usize,
    threads: usize,
    priority: i32,
) -> Vec<f32> {
    matvec_parallel_f16_strided(input, weight, in_dim, in_dim, out_dim, threads, priority)
}

/// Same as [`matvec_parallel_f16`] but with a row `stride` (in f16 elements).
/// A stride slightly larger than `in_dim` breaks L1 cache-set aliasing when
/// `in_dim * 2` is a power-of-two multiple of the cache set count.
pub fn matvec_parallel_f16_strided(
    input: &[f32],
    weight: &[u16],
    in_dim: usize,
    stride: usize,
    out_dim: usize,
    threads: usize,
    priority: i32,
) -> Vec<f32> {
    let stride = stride.max(in_dim);
    let needed = (out_dim - 1) * stride + in_dim;
    if in_dim == 0 || out_dim == 0 || weight.len() < needed {
        return vec![0.0; out_dim];
    }
    let mut out = vec![0.0f32; out_dim];
    let chunk = (out_dim + threads.max(1) - 1) / threads.max(1);
    let out_ptr = out.as_mut_ptr();
    let w_ptr = weight.as_ptr();
    let x_ptr = input.as_ptr();
    let simd = is_x86_f16c();
    let mut jobs = Vec::with_capacity(threads.max(1));
    for t in 0..threads.max(1) {
        let start = t * chunk;
        let end = (start + chunk).min(out_dim);
        if start >= end {
            break;
        }
        let rows = end - start;
        let out_p = novium_virt_kernels::parallel::SendPtr::new(unsafe { out_ptr.add(start) });
        let w_p =
            novium_virt_kernels::parallel::SendConstPtr::new(unsafe { w_ptr.add(start * stride) });
        let x_p = novium_virt_kernels::parallel::SendConstPtr::new(x_ptr);
        jobs.push(move || {
            let dst = unsafe { std::slice::from_raw_parts_mut(out_p.get(), rows) };
            let x = unsafe { std::slice::from_raw_parts(x_p.get(), in_dim) };
            for (i, row_out) in dst.iter_mut().enumerate() {
                let row = unsafe { std::slice::from_raw_parts(w_p.get().add(i * stride), in_dim) };
                *row_out = if simd {
                    unsafe { dot_f16_avx(x, row) }
                } else {
                    let mut acc = 0.0f32;
                    for (j, &w) in row.iter().enumerate() {
                        acc += x[j] * crate::model::quant::f16_to_f32(w);
                    }
                    acc
                };
            }
        });
    }
    novium_virt_kernels::parallel::parallel_run(threads, priority, jobs);
    out
}

fn is_x86_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx(x: &[f32], w: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len().min(w.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i)),
            _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(i) as *const __m128i)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i + 8)),
            _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(i + 8) as *const __m128i)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i + 16)),
            _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(i + 16) as *const __m128i)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(x.as_ptr().add(i + 24)),
            _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(i + 24) as *const __m128i)),
            acc3,
        );
        i += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), acc0);
    let mut total: f32 = buf.iter().sum();
    while i < n {
        total += x[i] * crate::model::quant::f16_to_f32(w[i]);
        i += 1;
    }
    total
}

/// Apply adjacent-pair RoPE to every head in a concatenated `[heads, head_dim]`
/// vector. `x` is the whole Q or K projection; rotating only `0..head_dim`
/// would leave all but the first head untouched.
pub fn apply_rope(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    if head_dim == 0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        for i in (0..head_dim).step_by(2) {
            let freq = theta.powf(-(i as f32) / head_dim as f32);
            let angle = pos as f32 * freq;
            let cos = angle.cos();
            let sin = angle.sin();
            let x0 = head[i];
            let x1 = head[i + 1];
            head[i] = x0 * cos - x1 * sin;
            head[i + 1] = x0 * sin + x1 * cos;
        }
    }
}

/// Qwen-style half-split RoPE: pair dimension `i` with `i + head_dim/2`.
/// Applied independently to every head in the concatenated Q/K vector.
pub fn apply_rope_half_split(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    if head_dim == 0 || head_dim % 2 != 0 {
        return;
    }
    let half = head_dim / 2;
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = theta.powf(-(2.0 * i as f32) / head_dim as f32);
            let angle = pos as f32 * freq;
            let cos = angle.cos();
            let sin = angle.sin();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x1 * cos + x0 * sin;
        }
    }
}

/// Apply the configured RoPE style to one head vector.
pub fn rope_for(x: &mut [f32], cfg: &AttentionConfig, pos: usize) {
    if cfg.rope_half_split {
        apply_rope_half_split(x, cfg.head_dim, pos, cfg.rope_theta);
    } else {
        apply_rope(x, cfg.head_dim, pos, cfg.rope_theta);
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
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            embedding_dim: 2,
            q_dim: 2,
            rope_half_split: false,
            max_seq_len: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            kv_tokens_per_block: 4,
            sparse_top_k: 0,
        };
        let mut store = PagedKvStore::new(4, cfg.kv_token_bytes() * 4);
        store.allocate_blocks(1, 0, 1).unwrap();
        write_kv(&mut store, 1, 0, 2, &cfg, &[1.0, 2.0], &[3.0, 4.0]).unwrap();
        let q = vec![1.0, 0.0];
        let out = attention_from_kv(&q, &store, 1, 0, 2, &cfg).unwrap();
        assert_eq!(out.len(), 2);
    }
}
