//! Decode-phase speed and token-generation quality helpers.
//!
//! These are pure, allocation-light building blocks intended to be wired into
//! [`super::InferenceEngine`] by the parent module. They do not perform I/O and
//! they do not own any model state; they only transform numeric buffers.
//!
//! The three concerns handled here are:
//!
//! * [`fused_qkv`] — collapse the three attention projections of one decode
//!   step into a single kernel call.
//! * [`LogitProcessor`] — an in-place version of the deterministic part of
//!   [`crate::sampling::sample`] (penalties + temperature + top-k/top-p/min-p).
//! * [`DecodeStats`] / [`early_stop`] — running throughput/acceptance telemetry
//!   and a thin re-export of [`crate::sampling::StopChecker`] stop semantics.
//!
//! # Division of work with the sampler
//!
//! [`LogitProcessor::process`] stops *before* the random draw. After it returns,
//! the caller performs the last two steps of [`crate::sampling::sample`]:
//! softmax the (already temperature-scaled, already filtered) logits and draw
//! from the caller's RNG. Masked-out tokens are set to a large finite negative
//! sentinel so any softmax-based sampler assigns them ~0 probability.

use crate::sampling::SamplingParams;
use std::cmp::Ordering;
use std::collections::HashMap;

/// Finite stand-in for `-inf`, identical to the one used by
/// [`crate::sampling`]. Keeping every logit finite avoids `NaN` propagation
/// through softmax accumulators.
const NEG_SENTINEL: f32 = -1.0e30;
/// Finite stand-in for `+inf`.
const POS_SENTINEL: f32 = 1.0e30;
/// Token id that sampling treats as EOS by default (`penalize_eos = false`).
const EOS_TOKEN_ID: u32 = 0;
/// EMA smoothing factor for [`DecodeStats`] (0 = never update, 1 = no memory).
const EMA_ALPHA: f32 = 0.2;

/// Replace `NaN` / `±inf` with finite sentinels, matching
/// `crate::sampling::finite`.
fn finite(v: f32) -> f32 {
    if v.is_nan() {
        NEG_SENTINEL
    } else if v == f32::INFINITY {
        POS_SENTINEL
    } else if v == f32::NEG_INFINITY {
        NEG_SENTINEL
    } else {
        v
    }
}

/// Numerically stable softmax over an index subset, byte-for-byte equivalent
/// to the private `stable_softmax` in [`crate::sampling`].
fn stable_softmax(vals: &[f32], idx: &[usize]) -> Vec<f32> {
    if idx.is_empty() {
        return Vec::new();
    }
    let mut max = f32::NEG_INFINITY;
    for &i in idx {
        if vals[i] > max {
            max = vals[i];
        }
    }
    if !max.is_finite() {
        max = 0.0;
    }
    let mut exps: Vec<f32> = idx.iter().map(|&i| (vals[i] - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return vec![1.0 / idx.len() as f32; idx.len()];
    }
    for e in exps.iter_mut() {
        *e /= sum;
    }
    exps
}

/// Compute the Q, K and V attention projections for a single token in one
/// [`novium_virt_kernels::matmul_f32`] call.
///
/// # GGUF row-major layout
///
/// GGUF stores a 2-D weight tensor row-major with rows = output channels and
/// columns = input channels. A `[out, in]` matrix is therefore flattened as
/// `w[row * in + col]`, and a matvec is `out[i] = Σ_j w[i * in + j] * x[j]`
/// (see [`crate::graph::attention::matvec`]).
///
/// `matmul_f32(a, b, c, m, n, k)` computes `c[i * n + j] = dot(a[i * k ..],
/// b[j * k ..])` with `b` also stored `[n, k]` — i.e. it transposes `b` on the
/// fly. That is exactly the GGUF layout: the weight rows become `b`'s rows.
///
/// This function stacks the three weight matrices into one
/// `[q_out + 2 * kv_out, in_dim]` matrix:
///
/// ```text
/// rows [0, q_out)                  -> Q weight
/// rows [q_out, q_out + kv_out)     -> K weight
/// rows [q_out + kv_out, q_out + 2*kv_out) -> V weight
/// ```
///
/// and runs a single `m = 1` (batch-of-one) matmul, then splits the result
/// back into `(q, k, v)`. Results match three separate `matvec` calls to
/// within `1e-3`: the kernel may use an AVX2/FMA dot product with a different
/// summation order than the scalar fallback, so tiny rounding differences are
/// expected and harmless.
///
/// Inputs shorter than their declared dimensions are zero-padded and inputs
/// longer than them are truncated, so a malformed weight can never trip the
/// kernel's length assertions.
pub fn fused_qkv(
    hidden: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    in_dim: usize,
    q_out: usize,
    kv_out: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = q_out.saturating_add(kv_out).saturating_add(kv_out);
    if total == 0 || in_dim == 0 {
        return (vec![0.0; q_out], vec![0.0; kv_out], vec![0.0; kv_out]);
    }

    // Batch-of-one activation, padded/truncated to exactly `in_dim`.
    let mut a = vec![0.0f32; in_dim];
    let copy = in_dim.min(hidden.len());
    a[..copy].copy_from_slice(&hidden[..copy]);

    // Single fused weight matrix in GGUF row-major order.
    let mut b = vec![0.0f32; total * in_dim];
    for (src, rows, dst_row) in [
        (q, q_out, 0usize),
        (k, kv_out, q_out),
        (v, kv_out, q_out + kv_out),
    ] {
        for r in 0..rows {
            let src_off = r.saturating_mul(in_dim);
            let row_len = in_dim.min(src.len().saturating_sub(src_off));
            if row_len > 0 {
                let dst = (dst_row + r) * in_dim;
                b[dst..dst + row_len].copy_from_slice(&src[src_off..src_off + row_len]);
            }
        }
    }

    let mut c = vec![0.0f32; total];
    novium_virt_kernels::matmul_f32(&a, &b, &mut c, 1, total, in_dim);

    let qo = c[..q_out].to_vec();
    let ko = c[q_out..q_out + kv_out].to_vec();
    let vo = c[q_out + kv_out..total].to_vec();
    (qo, ko, vo)
}

/// In-place preprocessor for logits, mirroring the deterministic half of
/// [`crate::sampling::sample`].
///
/// Field meanings are taken directly from [`SamplingParams`]. The processor
/// keeps generation history as token counts (fed by [`Self::observe`]) instead
/// of a `&[u32]` slice, so repeated calls stay O(vocab) rather than
/// O(vocab × history).
#[derive(Clone, Debug)]
pub struct LogitProcessor {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    /// Number of times each previously generated token id has been observed.
    pub counts: HashMap<u32, usize>,
}

impl Default for LogitProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LogitProcessor {
    /// Defaults mirroring [`SamplingParams::default`] for the fields this
    /// processor owns (frequency/presence penalties and token masks live in
    /// the sampler and are intentionally not represented here).
    pub fn new() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            counts: HashMap::new(),
        }
    }

    /// Copy the sampling knobs this processor supports from `params`.
    ///
    /// `typical_p`, `frequency_penalty`, `presence_penalty`, `bad_words` and
    /// `force_tokens` are not part of this struct: they remain the sampler's
    /// responsibility. `SamplingParams::default` leaves `typical_p = 1.0` and
    /// the other penalties at zero, so the common configuration is identical.
    pub fn from_sampling(params: &SamplingParams) -> Self {
        Self {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            repetition_penalty: params.repetition_penalty,
            counts: HashMap::new(),
        }
    }

    /// Record one generated token so the next [`Self::process`] applies the
    /// repetition penalty to it.
    pub fn observe(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
    }

    /// Apply repetition penalty, temperature, top-k, top-p and min-p in place.
    ///
    /// The operation order is the same as [`crate::sampling::sample`]:
    /// sanitize → repetition penalty → temperature → top-k → (softmax for
    /// nucleus thresholds) → top-p → min-p. Filtered logits are overwritten
    /// with `NEG_SENTINEL`; retained logits are the temperature-scaled,
    /// penalized values. A subsequent softmax over the whole slice therefore
    /// reproduces the sampler's final distribution.
    ///
    /// Greedy mode (`temperature <= 0`) only applies the repetition penalty
    /// and then masks everything except the penalized `argmax`. The sampler's
    /// greedy path returns `argmax` without temperature scaling or
    /// distribution filtering, so this makes any downstream softmax + draw
    /// deterministically return that same token.
    ///
    /// For bit-for-bit agreement with `sample`'s random draw, the caller
    /// should collect the surviving indices (`logit > NEG_SENTINEL / 2`), sort
    /// them by logit descending, softmax and draw — exactly step 11 of
    /// `sample`. Drawing in plain index order yields the same distribution
    /// but a different RNG-to-token mapping.
    ///
    /// EOS (token id 0) is exempt from the repetition penalty, matching the
    /// default `SamplingParams::penalize_eos = false`.
    pub fn process(&mut self, logits: &mut [f32]) {
        let n = logits.len();
        if n == 0 {
            return;
        }

        // 1. Sanitize in place.
        for v in logits.iter_mut() {
            *v = finite(*v);
        }

        // 2. Repetition penalty from observed counts.
        let rep = if self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0 {
            self.repetition_penalty
        } else {
            1.0
        };
        if rep != 1.0 && !self.counts.is_empty() {
            for i in 0..n {
                let id = i as u32;
                if id == EOS_TOKEN_ID || !self.counts.contains_key(&id) {
                    continue;
                }
                logits[i] = finite(if logits[i] > 0.0 {
                    logits[i] / rep
                } else {
                    logits[i] * rep
                });
            }
        }

        // 3. Greedy: keep only the penalized argmax so the sampler's final
        //    softmax + draw is deterministic and matches `sample`'s greedy path.
        if self.temperature <= 0.0 {
            let mut best = 0usize;
            for i in 1..n {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            for (i, v) in logits.iter_mut().enumerate() {
                if i != best {
                    *v = NEG_SENTINEL;
                }
            }
            return;
        }

        // 4. Temperature scaling.
        let temp = if self.temperature.is_finite() && self.temperature > 0.0 {
            self.temperature
        } else {
            1.0
        };
        for v in logits.iter_mut() {
            *v = finite(*v / temp);
        }

        // 5. Work on an ordered candidate list, exactly like `sample`.
        let mut candidates: Vec<usize> = (0..n).collect();
        if self.top_k > 0 && candidates.len() > self.top_k {
            candidates
                .sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(Ordering::Equal));
            candidates.truncate(self.top_k);
        }
        candidates.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(Ordering::Equal));
        let mut probs = stable_softmax(logits, &candidates);

        // 6. top-p (nucleus): shortest prefix reaching the target mass.
        if self.top_p < 1.0 {
            let tp = if self.top_p.is_finite() && self.top_p > 0.0 {
                self.top_p
            } else {
                0.0
            };
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (idx, &p) in probs.iter().enumerate() {
                cum += p;
                keep = idx + 1;
                if cum >= tp {
                    break;
                }
            }
            candidates.truncate(keep);
            probs.truncate(keep);
        }

        // 7. min-p: relative threshold versus the largest remaining mass.
        if self.min_p > 0.0 && self.min_p.is_finite() {
            if let Some(&max_p) = probs.first() {
                let threshold = self.min_p * max_p;
                let mut keep = 0usize;
                while keep < probs.len() && probs[keep] >= threshold {
                    keep += 1;
                }
                let keep = keep.max(1);
                candidates.truncate(keep);
            }
        }

        // 8. Write back: keep surviving logits, mask everything else.
        let mut keep = vec![false; n];
        for &i in &candidates {
            keep[i] = true;
        }
        for (i, v) in logits.iter_mut().enumerate() {
            if !keep[i] {
                *v = NEG_SENTINEL;
            }
        }
    }

    /// Forget all generation history while keeping the sampling parameters.
    /// Call at the start of a new sequence.
    pub fn reset(&mut self) {
        self.counts.clear();
    }
}

/// Running decode telemetry: exponentially weighted tokens/s and speculative
/// acceptance rate, plus a cumulative token count.
///
/// The EMA uses [`EMA_ALPHA`] and treats a zero previous value as "not yet
/// initialized" (the first observation is adopted directly). Both rates are
/// clamped so that `tokens_per_s() >= 0` and `0 <= acceptance() <= 1`.
#[derive(Clone, Debug, Default)]
pub struct DecodeStats {
    pub ema_tokens_per_s: f32,
    pub ema_acceptance: f32,
    pub total_tokens: u64,
}

impl DecodeStats {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold `n` tokens generated in `elapsed_ms` milliseconds into the stats.
    /// Non-positive / non-finite elapsed times are treated as no observation.
    pub fn update_tokens(&mut self, n: u64, elapsed_ms: f32) {
        self.total_tokens = self.total_tokens.saturating_add(n);
        let sample = if elapsed_ms.is_finite() && elapsed_ms > 0.0 {
            (n as f64 * 1000.0 / elapsed_ms as f64) as f32
        } else {
            0.0
        };
        let sample = if sample.is_finite() {
            sample.max(0.0)
        } else {
            0.0
        };
        self.ema_tokens_per_s = ema_step(self.ema_tokens_per_s, sample, EMA_ALPHA);
    }

    /// Fold one speculation round into the acceptance-rate EMA.
    pub fn update_speculation(&mut self, accepted: u64, proposed: u64) {
        let sample = if proposed > 0 {
            accepted as f32 / proposed as f32
        } else {
            0.0
        };
        let sample = if sample.is_finite() {
            sample.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.ema_acceptance = ema_step(self.ema_acceptance, sample, EMA_ALPHA);
    }

    pub fn tokens_per_s(&self) -> f32 {
        self.ema_tokens_per_s
    }

    pub fn acceptance(&self) -> f32 {
        self.ema_acceptance
    }
}

fn ema_step(prev: f32, sample: f32, alpha: f32) -> f32 {
    if prev == 0.0 {
        sample
    } else {
        alpha * sample + (1.0 - alpha) * prev
    }
}

/// Stop predicate equivalent to
/// `StopChecker { stop_ids: vec![eos], stop_strings: stops.to_vec() }`
/// evaluated with an empty `generated` slice: it fires when the last token is
/// EOS or when any non-empty stop string appears in the decoded `text`.
///
/// This is the re-exported helper form of
/// [`crate::sampling::StopChecker::should_stop`] for the common single-EOS,
/// string-only case used by the decode loop.
pub fn early_stop(text: &str, stops: &[String], last_token: u32, eos: u32) -> bool {
    if last_token == eos {
        return true;
    }
    stops.iter().any(|s| !s.is_empty() && text.contains(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::attention::matvec;
    use crate::sampling::sample;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Draw from processed logits using the same candidate ordering as
    /// `sampling::sample` (descending logit), so results are bit-for-bit
    /// comparable with a direct `sample` call.
    fn draw_processed(work: &[f32], rng: &mut impl Rng) -> usize {
        let mut idx: Vec<usize> = (0..work.len())
            .filter(|&i| work[i] > NEG_SENTINEL / 2.0)
            .collect();
        idx.sort_by(|&a, &b| work[b].partial_cmp(&work[a]).unwrap_or(Ordering::Equal));
        if idx.is_empty() {
            return 0;
        }
        let probs = stable_softmax(work, &idx);
        let r = rng.gen::<f32>();
        let mut acc = 0.0f32;
        for (k, &p) in probs.iter().enumerate() {
            acc += p;
            if r < acc {
                return idx[k];
            }
        }
        *idx.last().unwrap()
    }

    #[test]
    fn fused_qkv_matches_three_matvecs() {
        let in_dim = 9usize;
        let q_out = 12usize;
        let kv_out = 5usize;
        let hidden: Vec<f32> = (0..in_dim).map(|i| (i as f32) * 0.13 - 0.4).collect();
        let q: Vec<f32> = (0..q_out * in_dim)
            .map(|i| (i as f32 % 7.0) * 0.07 - 0.2)
            .collect();
        let k: Vec<f32> = (0..kv_out * in_dim)
            .map(|i| (i as f32 % 5.0) * -0.11 + 0.3)
            .collect();
        let v: Vec<f32> = (0..kv_out * in_dim)
            .map(|i| (i as f32 % 11.0) * 0.03 - 0.1)
            .collect();

        let (fq, fk, fv) = fused_qkv(&hidden, &q, &k, &v, in_dim, q_out, kv_out);
        let eq = matvec(&hidden, &q, in_dim, q_out);
        let ek = matvec(&hidden, &k, in_dim, kv_out);
        let ev = matvec(&hidden, &v, in_dim, kv_out);

        assert_eq!((fq.len(), fk.len(), fv.len()), (q_out, kv_out, kv_out));
        for (a, b) in fq.iter().zip(&eq) {
            assert!((a - b).abs() < 1e-3, "q mismatch: {a} vs {b}");
        }
        for (a, b) in fk.iter().zip(&ek) {
            assert!((a - b).abs() < 1e-3, "k mismatch: {a} vs {b}");
        }
        for (a, b) in fv.iter().zip(&ev) {
            assert!((a - b).abs() < 1e-3, "v mismatch: {a} vs {b}");
        }

        // Defensive: short/long inputs are padded/truncated, never panic.
        let (sq, sk, sv) = fused_qkv(&hidden[..3], &q, &k, &v, in_dim, q_out, kv_out);
        assert_eq!((sq.len(), sk.len(), sv.len()), (q_out, kv_out, kv_out));
    }

    #[test]
    fn logit_processor_greedy_matches_sample() {
        let logits = [0.1f32, 0.5, 0.3, 0.1];
        let mut params = SamplingParams::default();
        params.temperature = 0.0;
        params.repetition_penalty = 4.0;
        let history = [1u32, 1];

        let mut rng = StdRng::seed_from_u64(7);
        let expected = sample(&logits, &params, &mut rng, &history);

        let mut proc = LogitProcessor::from_sampling(&params);
        for &t in &history {
            proc.observe(t);
        }
        let mut work = logits;
        proc.process(&mut work);

        // token 1 was seen twice: 0.5 / 4 = 0.125, so argmax moves to token 2.
        assert_eq!(expected, 2);
        let alive: Vec<usize> = (0..work.len())
            .filter(|&i| work[i] > NEG_SENTINEL / 2.0)
            .collect();
        assert_eq!(alive, vec![expected]);
        assert!((work[expected] - logits[expected]).abs() < 1e-6);

        let mut rng2 = StdRng::seed_from_u64(7);
        assert_eq!(draw_processed(&work, &mut rng2), expected);

        // reset() drops history but keeps the parameters: argmax returns to 1.
        proc.reset();
        let mut fresh = logits;
        proc.process(&mut fresh);
        let alive2: Vec<usize> = (0..fresh.len())
            .filter(|&i| fresh[i] > NEG_SENTINEL / 2.0)
            .collect();
        assert_eq!(alive2, vec![1]);
    }

    #[test]
    fn logit_processor_top_k_matches_sample() {
        let logits = [0.1f32, 0.2, 0.3, 0.4, 0.5];
        let mut params = SamplingParams::default();
        params.temperature = 1.0;
        params.top_k = 2;
        params.top_p = 1.0;
        params.min_p = 0.0;
        params.repetition_penalty = 1.0;
        params.typical_p = 1.0;

        let mut proc = LogitProcessor::from_sampling(&params);
        let mut work = logits;
        proc.process(&mut work);

        let alive: Vec<usize> = (0..work.len())
            .filter(|&i| work[i] > NEG_SENTINEL / 2.0)
            .collect();
        assert_eq!(alive, vec![3, 4]);

        for seed in 0..50u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let a = sample(&logits, &params, &mut rng, &[]);
            let mut rng2 = StdRng::seed_from_u64(seed);
            let b = draw_processed(&work, &mut rng2);
            assert_eq!(a, b, "seed {seed}, a={a}, b={b}");
        }
    }

    #[test]
    fn logit_processor_top_p_and_min_p_match_sample() {
        // Combined repetition penalty + nucleus filtering.
        let logits = [0.0f32, 1.0, 2.0, 3.0];
        let mut params = SamplingParams::default();
        params.temperature = 1.0;
        params.top_k = 0;
        params.top_p = 0.5;
        params.min_p = 0.0;
        params.repetition_penalty = 4.0;
        let history = [3u32];

        let mut proc = LogitProcessor::from_sampling(&params);
        for &t in &history {
            proc.observe(t);
        }
        let mut work = logits;
        proc.process(&mut work);
        let alive: Vec<usize> = (0..work.len())
            .filter(|&i| work[i] > NEG_SENTINEL / 2.0)
            .collect();
        assert_eq!(alive, vec![2]);
        for seed in 0..20u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            assert_eq!(sample(&logits, &params, &mut rng, &history), 2);
            let mut rng2 = StdRng::seed_from_u64(seed);
            assert_eq!(draw_processed(&work, &mut rng2), 2);
        }

        // min-p keeps only the dominant token.
        let logits2 = [0.0f32, 1.0];
        let mut p2 = SamplingParams::default();
        p2.temperature = 1.0;
        p2.top_k = 0;
        p2.top_p = 1.0;
        p2.min_p = 0.5;
        let mut proc2 = LogitProcessor::from_sampling(&p2);
        let mut work2 = logits2;
        proc2.process(&mut work2);
        let alive2: Vec<usize> = (0..work2.len())
            .filter(|&i| work2[i] > NEG_SENTINEL / 2.0)
            .collect();
        assert_eq!(alive2, vec![1]);
        for seed in 0..20u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let a = sample(&logits2, &p2, &mut rng, &[]);
            let mut rng2 = StdRng::seed_from_u64(seed);
            assert_eq!(a, draw_processed(&work2, &mut rng2));
        }
    }

    #[test]
    fn decode_stats_ema_bounds() {
        let mut s = DecodeStats::new();
        assert_eq!(s.tokens_per_s(), 0.0);
        assert_eq!(s.acceptance(), 0.0);
        assert_eq!(s.total_tokens, 0);

        for _ in 0..100 {
            s.update_speculation(1, 1);
            s.update_tokens(10, 100.0);
        }
        assert!(
            (s.tokens_per_s() - 100.0).abs() < 1e-2,
            "{}",
            s.tokens_per_s()
        );
        assert!(
            s.acceptance() > 0.9 && s.acceptance() <= 1.0,
            "{}",
            s.acceptance()
        );
        assert_eq!(s.total_tokens, 1000);

        // Degenerate and out-of-range inputs stay finite and bounded.
        s.update_tokens(5, 0.0);
        s.update_tokens(5, f32::NAN);
        s.update_speculation(0, 0);
        s.update_speculation(9, 1);
        assert!(s.tokens_per_s().is_finite() && s.tokens_per_s() >= 0.0);
        assert!(s.acceptance().is_finite());
        assert!((0.0..=1.0).contains(&s.acceptance()));
    }

    #[test]
    fn early_stop_handles_eos_and_strings() {
        let stops = vec!["STOP".to_string(), "</end>".to_string(), String::new()];
        assert!(!early_stop("still going", &stops, 5, 0));
        assert!(early_stop("still going", &stops, 0, 0));
        assert!(early_stop("hello STOP world", &stops, 5, 0));
        assert!(early_stop("x </end>", &stops, 5, 0));
        // Empty stop strings are ignored.
        assert!(!early_stop("contains ", &stops, 5, 0));
        // A non-EOS token on empty text does not stop; the EOS id always does.
        assert!(!early_stop("", &stops, 0, 2));
        assert!(early_stop("", &stops, 2, 2));
    }
}
