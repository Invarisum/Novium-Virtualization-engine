//! Multi-head Latent Attention (MLA), explicit MHA/GQA helpers,
//! and hybrid attention scheduling.
//!
//! # Layout conventions (important)
//!
//! MLA compresses the per-token KV state into a small *latent* vector of
//! dimension `kv_lora_rank` and only keeps a small rotary (RoPE) key
//! `qk_rope_head_dim` uncompressed. This module uses the standard
//! **absorb-the-key-up-projection** formulation:
//!
//! * `q_nope` — `[num_heads, kv_lora_rank]`, row-major. For every query head
//!   this is the *absorbed* non-rotary query. Mathematically, if `c_q` is the
//!   compressed query latent (dim `q_lora_rank`) and `W_Q[h]` /
//!   `W_UK[group(h)]` are the query / key up-projections, then
//!   `q_nope[h] = (W_UK[group(h)]^T @ W_Q[h]) @ c_q`. [`absorb_weights`]
//!   produces the folded matrix `A_h = W_UK^H^T @ W_Q[h]` so callers only
//!   need to materialize `kv_lora_rank` numbers per head.
//! * `q_rope` — `[num_heads, qk_rope_head_dim]`, row-major. The rotary query
//!   component, already rotated by the caller.
//! * `MlaCache::k_latent[t]` — `[num_kv_heads, kv_lora_rank + qk_rope_head_dim]`,
//!   row-major. For each KV head the first `kv_lora_rank` floats are the
//!   compressed latent `c` (the "nope" part), followed by `qk_rope_head_dim`
//!   floats of rotary key `k_pe` (the "rope" part, already rotated).
//! * `MlaCache::v_latent[t]` — `[num_kv_heads, v_head_dim]`, row-major.
//! * Output — `[num_heads, v_head_dim]`, row-major.
//!
//! Query heads are mapped onto KV heads by uniform grouping
//! (`group = num_heads / num_kv_heads`, `kv_head = head / group`), so
//! `num_heads` must be a multiple of `num_kv_heads`. Setting
//! `num_kv_heads == num_heads` recovers plain multi-head attention; smaller
//! values give grouped-query attention.
//!
//! Cache entries are appended in increasing position order; `positions` is
//! kept for introspection and [`mla_attention`] indexes by token slot.

use anyhow::Result;
use novium_virt_kernels::dot_f32;

/// Configuration for Multi-head Latent Attention.
#[derive(Debug, Clone)]
pub struct MlaConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f32,
    pub max_seq_len: usize,
}

/// Compressed KV cache used by [`mla_attention`].
///
/// Each entry is appended with [`MlaCache::append`]. See the module docs for
/// the exact row layout of `k_latent` / `v_latent`.
#[derive(Debug, Clone, Default)]
pub struct MlaCache {
    /// Per-token key: `[kv_lora_rank (nope/latent) ‖ qk_rope_head_dim (rope)]`
    /// for every KV head.
    pub k_latent: Vec<Vec<f32>>,
    /// Per-token value: `[v_head_dim]` for every KV head.
    pub v_latent: Vec<Vec<f32>>,
    /// Position associated with each appended token slot.
    pub positions: Vec<usize>,
}

impl MlaCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one token's compressed latent key and value at `pos`.
    pub fn append(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        self.k_latent.push(k.to_vec());
        self.v_latent.push(v.to_vec());
        self.positions.push(pos);
    }

    pub fn len(&self) -> usize {
        self.k_latent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.k_latent.is_empty()
    }
}

/// MLA decode attention over cached latents for token slots `0..=pos`.
///
/// `q_nope` and `q_rope` use the absorbed / rotary layouts described in the
/// module docs. Scores use the standard MLA scale
/// `1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`, followed by a stable
/// softmax, then a weighted sum of the cached latent values.
pub fn mla_attention(
    q_nope: &[f32],
    q_rope: &[f32],
    cache: &MlaCache,
    cfg: &MlaConfig,
    pos: usize,
) -> Result<Vec<f32>> {
    if cfg.num_heads == 0 || cfg.num_kv_heads == 0 {
        anyhow::bail!("MLA config requires num_heads > 0 and num_kv_heads > 0");
    }
    if cfg.num_heads % cfg.num_kv_heads != 0 {
        anyhow::bail!(
            "num_heads ({}) must be a multiple of num_kv_heads ({})",
            cfg.num_heads,
            cfg.num_kv_heads
        );
    }
    if cfg.kv_lora_rank == 0 || cfg.v_head_dim == 0 {
        anyhow::bail!("MLA config requires kv_lora_rank > 0 and v_head_dim > 0");
    }

    let group = cfg.num_heads / cfg.num_kv_heads;
    let qlatent = cfg.kv_lora_rank;
    let rd = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let key_stride = qlatent + rd;
    let expected_k = cfg.num_kv_heads * key_stride;
    let expected_v = cfg.num_kv_heads * vd;

    if q_nope.len() != cfg.num_heads * qlatent {
        anyhow::bail!(
            "q_nope len {} != num_heads * kv_lora_rank ({})",
            q_nope.len(),
            cfg.num_heads * qlatent
        );
    }
    if q_rope.len() != cfg.num_heads * rd {
        anyhow::bail!(
            "q_rope len {} != num_heads * qk_rope_head_dim ({})",
            q_rope.len(),
            cfg.num_heads * rd
        );
    }

    let tokens = pos + 1;
    if cache.len() < tokens {
        anyhow::bail!(
            "MLA cache has {} entries but need {} to attend up to pos {}",
            cache.len(),
            tokens,
            pos
        );
    }
    for t in 0..tokens {
        if cache.k_latent[t].len() != expected_k || cache.v_latent[t].len() != expected_v {
            anyhow::bail!(
                "MLA cache entry {} has key len {} (want {}) / value len {} (want {})",
                t,
                cache.k_latent[t].len(),
                expected_k,
                cache.v_latent[t].len(),
                expected_v
            );
        }
    }

    let scale = 1.0 / ((cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) as f32).sqrt();
    let mut out = vec![0.0f32; cfg.num_heads * vd];

    for head in 0..cfg.num_heads {
        let kv_head = head / group;
        let qn = &q_nope[head * qlatent..(head + 1) * qlatent];
        let qr = &q_rope[head * rd..(head + 1) * rd];

        // 1. Scores against every cached key slot.
        let mut scores = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let krow = &cache.k_latent[t][kv_head * key_stride..(kv_head + 1) * key_stride];
            let (k_nope, k_rope) = krow.split_at(qlatent);
            let score = dot_f32(qn, k_nope) + dot_f32(qr, k_rope);
            scores.push(score * scale);
        }

        // 2. Stable softmax.
        let max = scores
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, |a, b| a.max(b));
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - max).exp();
            denom += *s;
        }
        if denom.is_finite() && denom > 0.0 {
            for s in &mut scores {
                *s /= denom;
            }
        } else {
            let uniform = 1.0 / tokens as f32;
            for s in &mut scores {
                *s = uniform;
            }
        }

        // 3. Weighted sum of cached values.
        let orow = &mut out[head * vd..(head + 1) * vd];
        for t in 0..tokens {
            let vrow = &cache.v_latent[t][kv_head * vd..(kv_head + 1) * vd];
            let w = scores[t];
            for d in 0..vd {
                orow[d] += w * vrow[d];
            }
        }
    }

    Ok(out)
}

/// Build the absorbed projection matrices for latent attention.
///
/// # Input layout
///
/// * `wq` — `[num_heads, qk_nope_head_dim, q_lora_rank]` row-major. Per query
///   head `h`, `W_Q[h] : [qk_nope_head_dim, q_lora_rank]` maps the compressed
///   query latent `c_q` to the head's non-rotary query `Q_h = W_Q[h] c_q`.
/// * `wkv` — `[num_kv_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank]`
///   row-major. Per KV head, the first `qk_nope_head_dim` rows are the latent
///   key up-projection `W_UK` and the next `v_head_dim` rows are the latent
///   value up-projection `W_UV`:
///   `K_h = W_UK[group(h)] c_kv`, `V_h = W_UV[group(h)] c_kv`.
///
/// # Output layout
///
/// * `w_q_absorbed` — `[num_heads, kv_lora_rank, q_lora_rank]`. For each head
///   `A_h = W_UK[group(h)]^T @ W_Q[h]`. Then
///   `(A_h c_q) · c_kv == (W_Q[h] c_q) · (W_UK[group(h)] c_kv) == Q_h · K_h`,
///   i.e. the key up-projection is folded into the query and attention can be
///   computed directly against the compressed latent `c_kv` (what
///   [`mla_attention`] consumes as `q_nope` / `k_latent`).
/// * `w_v_absorbed` — `[num_kv_heads, v_head_dim, kv_lora_rank]`, a copy of
///   `W_UV` extracted from `wkv`; values are produced straight from the
///   compressed latent with no further absorption needed.
///
/// Malformed (too-short) inputs yield two empty vectors.
pub fn absorb_weights(wq: &[f32], wkv: &[f32], cfg: &MlaConfig) -> (Vec<f32>, Vec<f32>) {
    let h = cfg.num_heads;
    let kh = cfg.num_kv_heads;
    let d = cfg.qk_nope_head_dim;
    let ql = cfg.q_lora_rank;
    let kl = cfg.kv_lora_rank;
    let vd = cfg.v_head_dim;
    if h == 0 || kh == 0 || d == 0 || ql == 0 || kl == 0 || vd == 0 {
        return (Vec::new(), Vec::new());
    }
    let need_q = h * d * ql;
    let need_kv = kh * (d + vd) * kl;
    if wq.len() < need_q || wkv.len() < need_kv {
        return (Vec::new(), Vec::new());
    }
    let group = (h / kh).max(1);
    let kv_stride = (d + vd) * kl;

    let mut q_absorbed = vec![0.0f32; h * kl * ql];
    let mut v_absorbed = vec![0.0f32; kh * vd * kl];

    for head in 0..h {
        let kv = (head / group).min(kh - 1);
        let wq_h = &wq[head * d * ql..(head + 1) * d * ql];
        let wkv_h = &wkv[kv * kv_stride..(kv + 1) * kv_stride];
        let uk_h = &wkv_h[..d * kl]; // [d, kl]
        let a_h = &mut q_absorbed[head * kl * ql..(head + 1) * kl * ql];
        // A_h[i, j] = sum_k W_UK[k, i] * W_Q[k, j].
        for i in 0..kl {
            for j in 0..ql {
                let mut acc = 0.0f32;
                for k in 0..d {
                    acc += uk_h[k * kl + i] * wq_h[k * ql + j];
                }
                a_h[i * ql + j] = acc;
            }
        }
    }

    for kv in 0..kh {
        let wkv_h = &wkv[kv * kv_stride..(kv + 1) * kv_stride];
        let uv_h = &wkv_h[d * kl..(d + vd) * kl]; // [vd, kl]
        let v_h = &mut v_absorbed[kv * vd * kl..(kv + 1) * vd * kl];
        v_h.copy_from_slice(uv_h);
    }

    (q_absorbed, v_absorbed)
}

/// The attention mechanism used by a layer in a hybrid schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    /// Plain multi-head attention (one KV head per query head).
    Mha,
    /// Grouped-query attention (several query heads share a KV head).
    Gqa,
    /// Multi-head latent attention.
    Mla,
    /// Full attention restricted to the last `window` tokens (inclusive).
    Sliding { window: usize },
    /// Attention restricted to the `top_k` highest-scoring keys.
    Sparse { top_k: usize },
}

/// A repeating per-layer attention schedule.
#[derive(Debug, Clone)]
pub struct HybridPattern {
    pub kinds: Vec<AttentionKind>,
}

impl HybridPattern {
    /// Attention kind for `layer`, wrapping around with modulo.
    ///
    /// An empty pattern falls back to [`AttentionKind::Mha`].
    pub fn kind_for_layer(&self, layer: usize) -> AttentionKind {
        if self.kinds.is_empty() {
            return AttentionKind::Mha;
        }
        self.kinds[layer % self.kinds.len()]
    }

    /// A schedule of `n` identical layers using `default`.
    pub fn from_layers(n: usize, default: AttentionKind) -> Self {
        Self {
            kinds: vec![default; n],
        }
    }
}

/// Whether token `t` is inside the causal sliding window ending at `pos`.
///
/// True iff `t <= pos` and `pos - t < window`. Thus `window == 1` attends to
/// only the current token, `window == 0` attends to none, and larger windows
/// include the `window` most recent tokens (current inclusive).
pub fn sliding_window_mask(pos: usize, t: usize, window: usize) -> bool {
    t <= pos && pos - t < window
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> MlaConfig {
        MlaConfig {
            num_heads: 4,
            num_kv_heads: 2,
            q_lora_rank: 16,
            kv_lora_rank: 8,
            qk_rope_head_dim: 4,
            qk_nope_head_dim: 8,
            v_head_dim: 6,
            rope_theta: 10_000.0,
            max_seq_len: 16,
        }
    }

    /// Tiny deterministic RNG so tests are reproducible without `rand`.
    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((self.0 >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
        }
    }

    fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for i in 0..a.len() {
            acc += a[i] * b[i];
        }
        acc
    }

    /// Independent scalar reference using the documented layout.
    fn naive_mla(
        q_nope: &[f32],
        q_rope: &[f32],
        cache: &MlaCache,
        cfg: &MlaConfig,
        pos: usize,
    ) -> Vec<f32> {
        let group = cfg.num_heads / cfg.num_kv_heads;
        let ql = cfg.kv_lora_rank;
        let rd = cfg.qk_rope_head_dim;
        let vd = cfg.v_head_dim;
        let ks = ql + rd;
        let scale = 1.0 / ((cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) as f32).sqrt();
        let tokens = pos + 1;
        let mut out = vec![0.0f32; cfg.num_heads * vd];
        for head in 0..cfg.num_heads {
            let kv = head / group;
            let qn = &q_nope[head * ql..(head + 1) * ql];
            let qr = &q_rope[head * rd..(head + 1) * rd];
            let mut scores = vec![0.0f32; tokens];
            for t in 0..tokens {
                let k = &cache.k_latent[t][kv * ks..(kv + 1) * ks];
                let s = scalar_dot(qn, &k[..ql]) + scalar_dot(qr, &k[ql..]);
                scores[t] = s * scale;
            }
            let mx = scores
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, |a, b| a.max(b));
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for s in &mut scores {
                *s /= sum;
            }
            for t in 0..tokens {
                let v = &cache.v_latent[t][kv * vd..(kv + 1) * vd];
                for d in 0..vd {
                    out[head * vd + d] += scores[t] * v[d];
                }
            }
        }
        out
    }

    #[test]
    fn mla_attention_matches_naive_reference() {
        let cfg = test_cfg();
        let mut rng = Lcg(0x1234_5678_9abc_def0);

        let q_nope: Vec<f32> = (0..cfg.num_heads * cfg.kv_lora_rank)
            .map(|_| rng.next_f32())
            .collect();
        let q_rope: Vec<f32> = (0..cfg.num_heads * cfg.qk_rope_head_dim)
            .map(|_| rng.next_f32())
            .collect();

        let positions = 6usize;
        let mut cache = MlaCache::new();
        for t in 0..positions {
            let k: Vec<f32> = (0..cfg.num_kv_heads * (cfg.kv_lora_rank + cfg.qk_rope_head_dim))
                .map(|_| rng.next_f32())
                .collect();
            let v: Vec<f32> = (0..cfg.num_kv_heads * cfg.v_head_dim)
                .map(|_| rng.next_f32())
                .collect();
            cache.append(t, &k, &v);
        }
        assert_eq!(cache.len(), positions);
        assert_eq!(cache.positions, vec![0, 1, 2, 3, 4, 5]);

        let pos = positions - 1;
        let got = mla_attention(&q_nope, &q_rope, &cache, &cfg, pos).unwrap();
        let want = naive_mla(&q_nope, &q_rope, &cache, &cfg, pos);

        assert_eq!(got.len(), cfg.num_heads * cfg.v_head_dim);
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "mismatch at {}: dot_f32 path {} vs scalar reference {}",
                i,
                a,
                b
            );
        }
    }

    #[test]
    fn absorb_weights_shapes() {
        let cfg = test_cfg();
        let wq = vec![0.01f32; cfg.num_heads * cfg.qk_nope_head_dim * cfg.q_lora_rank];
        let wkv = vec![
            0.02f32;
            cfg.num_kv_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim) * cfg.kv_lora_rank
        ];
        let (q_abs, v_abs) = absorb_weights(&wq, &wkv, &cfg);
        assert_eq!(
            q_abs.len(),
            cfg.num_heads * cfg.kv_lora_rank * cfg.q_lora_rank
        );
        assert_eq!(
            v_abs.len(),
            cfg.num_kv_heads * cfg.v_head_dim * cfg.kv_lora_rank
        );

        // Malformed inputs are handled without panicking.
        let (empty_q, empty_v) = absorb_weights(&[1.0], &[2.0], &cfg);
        assert!(empty_q.is_empty() && empty_v.is_empty());
    }

    #[test]
    fn absorb_weights_matches_explicit_score() {
        let cfg = test_cfg();
        let mut rng = Lcg(0xfeed_face_cafe_beef);
        let d = cfg.qk_nope_head_dim;
        let ql = cfg.q_lora_rank;
        let kl = cfg.kv_lora_rank;
        let vd = cfg.v_head_dim;
        let wq: Vec<f32> = (0..cfg.num_heads * d * ql)
            .map(|_| rng.next_f32())
            .collect();
        let wkv: Vec<f32> = (0..cfg.num_kv_heads * (d + vd) * kl)
            .map(|_| rng.next_f32())
            .collect();
        let (q_abs, _v_abs) = absorb_weights(&wq, &wkv, &cfg);

        let head = 2usize;
        let kv = head / (cfg.num_heads / cfg.num_kv_heads);
        let c_q: Vec<f32> = (0..ql).map(|_| rng.next_f32()).collect();
        let c_kv: Vec<f32> = (0..kl).map(|_| rng.next_f32()).collect();

        // Explicit: Q = W_Q[h] c_q, K = W_UK[kv] c_kv.
        let wq_h = &wq[head * d * ql..(head + 1) * d * ql];
        let kv_stride = (d + vd) * kl;
        let uk_h = &wkv[kv * kv_stride..kv * kv_stride + d * kl];
        let mut q_explicit = vec![0.0f32; d];
        let mut k_explicit = vec![0.0f32; d];
        for i in 0..d {
            for j in 0..ql {
                q_explicit[i] += wq_h[i * ql + j] * c_q[j];
            }
            for j in 0..kl {
                k_explicit[i] += uk_h[i * kl + j] * c_kv[j];
            }
        }
        let explicit = scalar_dot(&q_explicit, &k_explicit);

        // Absorbed: q' = A_h c_q, then q' · c_kv.
        let a_h = &q_abs[head * kl * ql..(head + 1) * kl * ql];
        let mut q_absorbed = vec![0.0f32; kl];
        for i in 0..kl {
            for j in 0..ql {
                q_absorbed[i] += a_h[i * ql + j] * c_q[j];
            }
        }
        let absorbed = scalar_dot(&q_absorbed, &c_kv);

        assert!(
            (explicit - absorbed).abs() < 1e-3,
            "explicit {} vs absorbed {}",
            explicit,
            absorbed
        );
    }

    #[test]
    fn hybrid_pattern_cycles_and_fills() {
        use AttentionKind::*;
        let pattern = HybridPattern {
            kinds: vec![Mha, Mla, Sliding { window: 4 }],
        };
        assert_eq!(pattern.kind_for_layer(0), Mha);
        assert_eq!(pattern.kind_for_layer(1), Mla);
        assert_eq!(pattern.kind_for_layer(2), Sliding { window: 4 });
        assert_eq!(pattern.kind_for_layer(3), Mha);
        assert_eq!(pattern.kind_for_layer(7), Mla);
        assert_eq!(pattern.kind_for_layer(8), Sliding { window: 4 });

        let uniform = HybridPattern::from_layers(3, Gqa);
        assert_eq!(uniform.kind_for_layer(0), Gqa);
        assert_eq!(uniform.kind_for_layer(2), Gqa);
        assert_eq!(uniform.kind_for_layer(99), Gqa);

        let empty = HybridPattern { kinds: vec![] };
        assert_eq!(empty.kind_for_layer(5), Mha);
    }

    #[test]
    fn sliding_mask_boundaries() {
        // window 4 around pos 10 covers tokens 7,8,9,10.
        assert!(sliding_window_mask(10, 10, 4));
        assert!(sliding_window_mask(10, 9, 4));
        assert!(sliding_window_mask(10, 7, 4));
        assert!(!sliding_window_mask(10, 6, 4));
        assert!(!sliding_window_mask(10, 11, 4)); // no future tokens

        assert!(sliding_window_mask(5, 5, 1));
        assert!(!sliding_window_mask(5, 4, 1));
        assert!(!sliding_window_mask(5, 5, 0));
    }
}
