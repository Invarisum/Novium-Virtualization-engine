//! Sparse attention kernels with block- and token-level selection.
//!
//! The K/V layout is the same flat paged layout used by
//! [`crate::paged_attention_decode`]:
//!
//! ```text
//! ((physical_block * tokens_per_block + slot) * kv_dim) + kv_head * head_dim + d
//! ```
//!
//! Logical block `b` maps through `block_table[b]` to a physical block; query
//! head `h` reads kv head `h % num_kv_heads` (GQA).
//!
//! Two sparse decode variants are provided:
//!   * [`sparse_attention_decode`] (CSA): pick the `top_k_blocks` blocks with
//!     the largest aggregated `max_head dot(q_head, block_mean_key)` score,
//!     then run exact online-softmax attention over tokens in those blocks.
//!   * [`sparse_attention_decode_v2`] (CSA2): coarse top-k blocks, then fine
//!     top-k tokens within them by token-level QK score, then exact attention.
//!
//! Selection aggregates heads with `max`, so all heads share the same selected
//! token set (GQA friendly). Work is `O(selected_blocks * tokens_per_block)`
//! and the only extra storage beyond the output is the block means / scores.

use crate::{dot_f32, flash_attention_masked};

// ---------------------------------------------------------------------------
// Indexing & selection helpers
// ---------------------------------------------------------------------------

/// Base offset of the KV vector for global token `token` and kv head `kv_head`.
///
/// Returns `None` for missing logical blocks, overflow, or bad dimensions.
#[inline]
fn token_base(
    token: usize,
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    kv_head: usize,
    head_dim: usize,
) -> Option<usize> {
    if tokens_per_block == 0 {
        return None;
    }
    let block_idx = token / tokens_per_block;
    if block_idx >= block_table.len() {
        return None;
    }
    let phys = block_table[block_idx];
    let slot = token - block_idx * tokens_per_block;
    let h_off = kv_head.checked_mul(head_dim)?;
    phys.checked_mul(tokens_per_block)
        .and_then(|v| v.checked_add(slot))
        .and_then(|v| v.checked_mul(kv_dim))
        .and_then(|v| v.checked_add(h_off))
}

#[inline]
fn valid_selection_dims(
    q: &[f32],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
) -> bool {
    tokens_per_block != 0
        && head_dim != 0
        && num_heads != 0
        && num_kv_heads != 0
        && kv_dim >= num_kv_heads * head_dim
        && q.len() >= num_heads * head_dim
}

#[inline]
fn sort_scores_desc(scores: &mut [(usize, f32)]) {
    use std::cmp::Ordering;
    scores.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
}

/// Score every logical block that covers tokens `0..=pos`.
///
/// The score of a block is `max_over_heads dot(q_head, mean_key_of_block) *
/// scale`, where the mean is taken over that block's valid tokens for the kv
/// head the query head reads. Returns `(logical_block, score)` pairs; blocks
/// with no valid token or non-finite score are omitted.
pub fn block_scores(
    q: &[f32],
    k_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
    scale: f32,
) -> Vec<(usize, f32)> {
    let mut result = Vec::new();
    if !valid_selection_dims(
        q,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
    ) || block_table.is_empty()
    {
        return result;
    }

    let last_block = pos / tokens_per_block;
    let mut means = vec![0.0f32; num_kv_heads * head_dim];
    let mut counts = vec![0usize; num_kv_heads];
    let mut mean_buf = vec![0.0f32; head_dim];

    for b in 0..=last_block {
        if b >= block_table.len() {
            continue;
        }
        for v in means.iter_mut() {
            *v = 0.0;
        }
        for c in counts.iter_mut() {
            *c = 0;
        }

        let t0 = b * tokens_per_block;
        let t1 = (t0 + tokens_per_block - 1).min(pos);
        for t in t0..=t1 {
            for kh in 0..num_kv_heads {
                let base = match token_base(
                    t,
                    block_table,
                    tokens_per_block,
                    kv_dim,
                    kh,
                    head_dim,
                ) {
                    Some(v) => v,
                    None => continue,
                };
                let end = match base.checked_add(head_dim) {
                    Some(v) => v,
                    None => continue,
                };
                if end > k_blocks.len() {
                    continue;
                }
                let off = kh * head_dim;
                for d in 0..head_dim {
                    means[off + d] += k_blocks[base + d];
                }
                counts[kh] += 1;
            }
        }

        let mut best = f32::NEG_INFINITY;
        for h in 0..num_heads {
            let kh = h % num_kv_heads;
            if counts[kh] == 0 {
                continue;
            }
            let inv = 1.0 / counts[kh] as f32;
            let off = kh * head_dim;
            for d in 0..head_dim {
                mean_buf[d] = means[off + d] * inv;
            }
            let q_row = &q[h * head_dim..(h + 1) * head_dim];
            let s = dot_f32(q_row, &mean_buf) * scale;
            if s.is_finite() && s > best {
                best = s;
            }
        }
        if best > f32::NEG_INFINITY {
            result.push((b, best));
        }
    }
    result
}

/// Coarse selection: return the `top_k_blocks` highest-scoring logical blocks,
/// highest score first (ties broken by lower block index).
pub fn select_top_k_blocks(
    q: &[f32],
    k_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
    top_k_blocks: usize,
    scale: f32,
) -> Vec<usize> {
    let mut scores = block_scores(
        q,
        k_blocks,
        block_table,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
        pos,
        scale,
    );
    sort_scores_desc(&mut scores);
    scores.truncate(top_k_blocks);
    scores.into_iter().map(|(b, _)| b).collect()
}

/// Fine selection: within `candidate_blocks`, score every token by
/// `max_over_heads dot(q_head, k_token[kv_head]) * scale` and return the
/// `top_k_tokens` best global token indices, sorted ascending.
pub fn select_top_k_tokens(
    q: &[f32],
    k_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
    scale: f32,
    candidate_blocks: &[usize],
    top_k_tokens: usize,
) -> Vec<usize> {
    let mut tokens = Vec::new();
    if !valid_selection_dims(
        q,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
    ) || top_k_tokens == 0
    {
        return tokens;
    }

    let mut blocks = candidate_blocks.to_vec();
    blocks.sort_unstable();
    blocks.dedup();

    let mut scored: Vec<(f32, usize)> = Vec::new(); // (score, token)
    for b in blocks {
        if b >= block_table.len() {
            continue;
        }
        let t0 = b * tokens_per_block;
        let t1 = (t0 + tokens_per_block - 1).min(pos);
        for t in t0..=t1 {
            let mut best = f32::NEG_INFINITY;
            for h in 0..num_heads {
                let kh = h % num_kv_heads;
                let base = match token_base(
                    t,
                    block_table,
                    tokens_per_block,
                    kv_dim,
                    kh,
                    head_dim,
                ) {
                    Some(v) => v,
                    None => continue,
                };
                let end = match base.checked_add(head_dim) {
                    Some(v) => v,
                    None => continue,
                };
                if end > k_blocks.len() {
                    continue;
                }
                let q_row = &q[h * head_dim..(h + 1) * head_dim];
                let s = dot_f32(q_row, &k_blocks[base..end]) * scale;
                if s.is_finite() && s > best {
                    best = s;
                }
            }
            if best > f32::NEG_INFINITY {
                scored.push((best, t));
            }
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    scored.truncate(top_k_tokens);
    tokens.extend(scored.into_iter().map(|(_, t)| t));
    tokens.sort_unstable();
    tokens
}

/// Expand logical blocks into the ascending list of global tokens they cover
/// (respecting `pos` and the block table length).
fn tokens_of_blocks(
    blocks: &[usize],
    tokens_per_block: usize,
    pos: usize,
    table_len: usize,
) -> Vec<usize> {
    let mut tokens = Vec::new();
    for &b in blocks {
        if b >= table_len {
            continue;
        }
        let t0 = b * tokens_per_block;
        let t1 = (t0 + tokens_per_block - 1).min(pos);
        for t in t0..=t1 {
            tokens.push(t);
        }
    }
    tokens.sort_unstable();
    tokens.dedup();
    tokens
}

// ---------------------------------------------------------------------------
// Exact attention over a selected token set
// ---------------------------------------------------------------------------

/// Online-softmax attention for one query row over a list of global tokens.
/// Mirrors `paged_attention_head`'s update order so full selection reproduces
/// dense paged attention bit-for-bit.
#[inline]
fn sparse_attention_head(
    q_row: &[f32],
    selected_tokens: &[usize],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    kv_head: usize,
    scale: f32,
) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    let mut l = 0.0f32;
    let mut acc = vec![0.0f32; head_dim];

    for &t in selected_tokens {
        let base = match token_base(
            t,
            block_table,
            tokens_per_block,
            kv_dim,
            kv_head,
            head_dim,
        ) {
            Some(v) => v,
            None => continue,
        };
        let end = match base.checked_add(head_dim) {
            Some(v) => v,
            None => continue,
        };
        if end > k_blocks.len() || end > v_blocks.len() {
            continue;
        }
        let score = dot_f32(q_row, &k_blocks[base..end]) * scale;
        if !score.is_finite() {
            continue;
        }

        let m_new = if score > m { score } else { m };
        let alpha = (m - m_new).exp();
        let p = (score - m_new).exp();
        if alpha != 1.0 && l > 0.0 {
            for a in acc.iter_mut() {
                *a *= alpha;
            }
        }
        for d in 0..head_dim {
            acc[d] += p * v_blocks[base + d];
        }
        l = l * alpha + p;
        m = m_new;
    }

    if l > 0.0 {
        let inv = 1.0 / l;
        for a in acc.iter_mut() {
            *a *= inv;
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn sparse_attention_all_heads(
    q: &[f32],
    selected_tokens: &[usize],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_heads * head_dim];
    for h in 0..num_heads {
        let q_row = &q[h * head_dim..(h + 1) * head_dim];
        let o = sparse_attention_head(
            q_row,
            selected_tokens,
            k_blocks,
            v_blocks,
            block_table,
            tokens_per_block,
            kv_dim,
            head_dim,
            h % num_kv_heads,
            scale,
        );
        out[h * head_dim..(h + 1) * head_dim].copy_from_slice(&o);
    }
    out
}

// ---------------------------------------------------------------------------
// Public decode kernels
// ---------------------------------------------------------------------------

/// CSA decode: coarse block selection by aggregated mean-key score, then exact
/// attention over every token in the selected blocks.
///
/// Set `top_k_blocks` to the number of logical blocks covering `0..=pos` to
/// recover dense [`crate::paged_attention_decode`] exactly.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_decode(
    q: &[f32],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
    top_k_blocks: usize,
    scale: f32,
) -> Vec<f32> {
    if !valid_selection_dims(
        q,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
    ) {
        return Vec::new();
    }
    let blocks = select_top_k_blocks(
        q,
        k_blocks,
        block_table,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
        pos,
        top_k_blocks,
        scale,
    );
    let tokens = tokens_of_blocks(&blocks, tokens_per_block, pos, block_table.len());
    sparse_attention_all_heads(
        q,
        &tokens,
        k_blocks,
        v_blocks,
        block_table,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
        scale,
    )
}

/// CSA2 decode: two-stage sparse attention.
///
/// 1. Coarse: select `top_k_blocks` blocks by aggregated mean-key score.
/// 2. Fine: within those blocks keep the `top_k_tokens` tokens with the
///    largest aggregated token-level QK score.
/// 3. Exact online-softmax attention over the surviving tokens.
///
/// With both top-k values large enough to cover all tokens this matches dense
/// [`crate::paged_attention_decode`].
#[allow(clippy::too_many_arguments)]
pub fn sparse_attention_decode_v2(
    q: &[f32],
    k_blocks: &[f32],
    v_blocks: &[f32],
    block_table: &[usize],
    tokens_per_block: usize,
    kv_dim: usize,
    head_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    pos: usize,
    top_k_blocks: usize,
    top_k_tokens: usize,
    scale: f32,
) -> Vec<f32> {
    if !valid_selection_dims(
        q,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
    ) {
        return Vec::new();
    }
    let blocks = select_top_k_blocks(
        q,
        k_blocks,
        block_table,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
        pos,
        top_k_blocks,
        scale,
    );
    let tokens = select_top_k_tokens(
        q,
        k_blocks,
        block_table,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
        pos,
        scale,
        &blocks,
        top_k_tokens,
    );
    sparse_attention_all_heads(
        q,
        &tokens,
        k_blocks,
        v_blocks,
        block_table,
        tokens_per_block,
        kv_dim,
        head_dim,
        num_heads,
        num_kv_heads,
        scale,
    )
}

/// Variable-length ("packed") flash attention.
///
/// `q`, `k`, `v` are packed row-major `[total_rows, head_dim]` buffers holding
/// `q_lens.len()` sequences; `q_lens[i]` / `kv_lens[i]` give that sequence's
/// query and key/value row counts. Each sequence is dispatched to
/// [`crate::flash_attention_masked`] (non-causal) with the correct buffer
/// offsets and the results are concatenated into a packed output of shape
/// `[sum(q_lens), head_dim]`.
pub fn flash_attention_varlen(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_lens: &[usize],
    kv_lens: &[usize],
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    if head_dim == 0 || q_lens.is_empty() || q_lens.len() != kv_lens.len() {
        return Vec::new();
    }
    let total_q: usize = q_lens.iter().sum();
    let mut out = Vec::with_capacity(total_q.saturating_mul(head_dim));
    let mut q_off = 0usize;
    let mut kv_off = 0usize;

    for (&ql, &kvl) in q_lens.iter().zip(kv_lens.iter()) {
        let qn = ql.saturating_mul(head_dim);
        let kn = kvl.saturating_mul(head_dim);
        let q_end = q_off.saturating_add(qn);
        let kv_end = kv_off.saturating_add(kn);

        if ql == 0 {
            // nothing to emit for this sequence
        } else if kvl == 0
            || q_end > q.len()
            || kv_end > k.len()
            || kv_end > v.len()
        {
            out.resize(out.len() + qn, 0.0);
        } else {
            let start = out.len();
            let o = flash_attention_masked(
                &q[q_off..q_end],
                &k[kv_off..kv_end],
                &v[kv_off..kv_end],
                ql,
                kvl,
                head_dim,
                scale,
                false,
            );
            out.extend_from_slice(&o);
            if out.len() < start + qn {
                out.resize(start + qn, 0.0);
            }
        }
        q_off = q_end;
        kv_off = kv_end;
    }
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{flash_attention, paged_attention_decode};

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

    // 3 physical blocks of 4 tokens, shuffled logical->physical table.
    struct Fixture {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        table: Vec<usize>,
        tpb: usize,
        kv_dim: usize,
        head_dim: usize,
        nh: usize,
        nkv: usize,
        pos: usize,
        scale: f32,
    }

    fn fixture(pos: usize, seed: u32) -> Fixture {
        let tpb = 4usize;
        let blocks = 3usize;
        let head_dim = 8usize;
        let nh = 4usize;
        let nkv = 2usize;
        let kv_dim = nkv * head_dim;
        let q = pseudo(nh * head_dim, seed);
        let per_block = tpb * kv_dim;
        let k = pseudo(blocks * per_block, seed + 1);
        let v = pseudo(blocks * per_block, seed + 2);
        let table = vec![2usize, 0, 1];
        let scale = 1.0 / (head_dim as f32).sqrt();
        Fixture {
            q,
            k,
            v,
            table,
            tpb,
            kv_dim,
            head_dim,
            nh,
            nkv,
            pos,
            scale,
        }
    }

    #[test]
    fn test_csa_matches_dense_when_all_blocks_selected() {
        let f = fixture(9, 7); // pos spans all 3 logical blocks
        let all_blocks = f.pos / f.tpb + 1;
        let got = sparse_attention_decode(
            &f.q,
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            all_blocks,
            f.scale,
        );
        let want = paged_attention_decode(
            &f.q,
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            f.scale,
        );
        assert_eq!(got.len(), f.nh * f.head_dim);
        assert_close(&got, &want, 1e-4);
    }

    #[test]
    fn test_csa2_matches_dense_when_all_tokens_selected() {
        let f = fixture(9, 19);
        let all_blocks = f.pos / f.tpb + 1;
        let all_tokens = f.pos + 1;
        let got = sparse_attention_decode_v2(
            &f.q,
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            all_blocks,
            all_tokens,
            f.scale,
        );
        let want = paged_attention_decode(
            &f.q,
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            f.scale,
        );
        assert_close(&got, &want, 1e-4);
    }

    #[test]
    fn test_selection_counts_and_sparse_shape() {
        let f = fixture(9, 23);
        let scores = block_scores(
            &f.q,
            &f.k,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            f.scale,
        );
        assert_eq!(scores.len(), 3);

        let one = select_top_k_blocks(
            &f.q,
            &f.k,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            1,
            f.scale,
        );
        assert_eq!(one.len(), 1);
        let all = select_top_k_blocks(
            &f.q,
            &f.k,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            99,
            f.scale,
        );
        assert_eq!(all.len(), 3);

        let few = select_top_k_tokens(
            &f.q,
            &f.k,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            f.scale,
            &all,
            5,
        );
        assert_eq!(few.len(), 5);
        assert!(few.windows(2).all(|w| w[0] < w[1]), "tokens must be sorted");

        let all_tokens = select_top_k_tokens(
            &f.q,
            &f.k,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            f.scale,
            &all,
            1000,
        );
        assert_eq!(all_tokens.len(), f.pos + 1);
        assert_eq!(all_tokens, (0..=f.pos).collect::<Vec<usize>>());

        // Sparse kernels still return correctly shaped, finite outputs.
        let got = sparse_attention_decode(
            &f.q,
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            1,
            f.scale,
        );
        assert_eq!(got.len(), f.nh * f.head_dim);
        assert!(got.iter().all(|x| x.is_finite()));

        let got2 = sparse_attention_decode_v2(
            &f.q,
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            2,
            4,
            f.scale,
        );
        assert_eq!(got2.len(), f.nh * f.head_dim);
        assert!(got2.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_csa2_gqa_head_sharing() {
        let mut f = fixture(9, 31);
        let d = f.head_dim;
        // Heads 0 and 2 both map to kv head 0; identical queries -> identical output.
        let src = f.q[2 * d..3 * d].to_vec();
        f.q[0..d].copy_from_slice(&src);
        let got = sparse_attention_decode_v2(
            &f.q,
            &f.k,
            &f.v,
            &f.table,
            f.tpb,
            f.kv_dim,
            f.head_dim,
            f.nh,
            f.nkv,
            f.pos,
            2,
            8,
            f.scale,
        );
        assert_close(&got[0..d], &got[2 * d..3 * d], 0.0);
    }

    #[test]
    fn test_sparse_edge_guards() {
        let f = fixture(7, 41);
        assert!(sparse_attention_decode(
            &[], &f.k, &f.v, &f.table, f.tpb, f.kv_dim, f.head_dim,
            f.nh, f.nkv, f.pos, 2, f.scale,
        ).is_empty());
        assert!(sparse_attention_decode(
            &f.q, &f.k, &f.v, &f.table, 0, f.kv_dim, f.head_dim,
            f.nh, f.nkv, f.pos, 2, f.scale,
        ).is_empty());
        assert!(sparse_attention_decode_v2(
            &f.q, &f.k, &f.v, &f.table, f.tpb, f.kv_dim, 0,
            f.nh, f.nkv, f.pos, 2, 4, f.scale,
        ).is_empty());
        assert!(flash_attention_varlen(&f.q, &f.k, &f.v, &[1], &[], 8, f.scale).is_empty());
    }

    #[test]
    fn test_flash_attention_varlen_matches_concatenated_dense() {
        let d = 4usize;
        let q_lens = [3usize, 2, 4];
        let kv_lens = [5usize, 3, 6];
        let total_q: usize = q_lens.iter().sum();
        let total_kv: usize = kv_lens.iter().sum();
        let q = pseudo(total_q * d, 61);
        let k = pseudo(total_kv * d, 62);
        let v = pseudo(total_kv * d, 63);
        let scale = 1.0 / (d as f32).sqrt();

        let got = flash_attention_varlen(&q, &k, &v, &q_lens, &kv_lens, d, scale);

        let mut want = Vec::with_capacity(got.len());
        let (mut qo, mut ko) = (0usize, 0usize);
        for (&ql, &kvl) in q_lens.iter().zip(kv_lens.iter()) {
            let piece = flash_attention(
                &q[qo * d..(qo + ql) * d],
                &k[ko * d..(ko + kvl) * d],
                &v[ko * d..(ko + kvl) * d],
                d,
                scale,
            );
            want.extend_from_slice(&piece);
            qo += ql;
            ko += kvl;
        }
        assert_close(&got, &want, 1e-3);
    }
}
