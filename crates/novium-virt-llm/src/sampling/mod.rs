//! Token sampling strategies.
//!
//! Implements a single-shot sampler used by the decode loop:
//! forced/bad-token constraints, repetition / frequency / presence
//! penalties, temperature, top-k, top-p (nucleus), min-p and typical-p
//! filtering, a numerically stable softmax and deterministic draws from the
//! caller-supplied RNG. Also provides log-probability reporting for API
//! responses and a stop-sequence checker.

pub mod guided;

use rand::Rng;
use std::cmp::Ordering;

/// Finite stand-in for `-inf` / `NaN` so all downstream arithmetic stays finite.
const NEG_SENTINEL: f32 = -1.0e30;
/// Finite stand-in for `+inf`.
const POS_SENTINEL: f32 = 1.0e30;
/// Token id treated as EOS for `penalize_eos` (tokenizers in this stack reserve 0).
const EOS_TOKEN_ID: u32 = 0;
/// Floor used inside `ln` when scoring typical-p distances.
const PROB_EPS: f32 = 1.0e-12;

/// Configuration for [`sample`] / [`sample_token`].
#[derive(Clone, Debug)]
pub struct SamplingParams {
    /// Sampling temperature. `<= 0.0` selects greedy decoding.
    pub temperature: f32,
    /// Keep only the `top_k` highest-logit tokens. `0` keeps all.
    pub top_k: usize,
    /// Nucleus mass to keep (in `[0, 1]`). `>= 1.0` disables filtering.
    pub top_p: f32,
    /// Keep tokens with `p >= min_p * max_p`. `0.0` disables filtering.
    pub min_p: f32,
    /// Typical-p mass to keep (in `(0, 1]`). `1.0` disables filtering.
    pub typical_p: f32,
    /// Penalty applied to already-generated tokens (`> 1` discourages repeats).
    pub repetition_penalty: f32,
    /// Subtract `frequency_penalty * count` from a token's logit.
    pub frequency_penalty: f32,
    /// Subtract `presence_penalty` once per distinct previously-seen token.
    pub presence_penalty: f32,
    /// Seed for reproducible RNG initialization (the engine seeds its RNG with it).
    pub seed: u64,
    /// Beam count; beam expansion is driven by the engine, not this sampler.
    pub num_beams: usize,
    /// Whether penalties may be applied to the EOS token (id 0).
    pub penalize_eos: bool,
    /// Token ids that must never be sampled.
    pub bad_words: Vec<u32>,
    /// When non-empty, only these token ids may be sampled (a whitelist).
    pub force_tokens: Vec<u32>,
    /// Reproducible mode: the engine uses the seeded RNG and ordered reductions.
    pub deterministic: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            typical_p: 1.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 42,
            num_beams: 1,
            penalize_eos: false,
            bad_words: Vec::new(),
            force_tokens: Vec::new(),
            deterministic: false,
        }
    }
}

impl SamplingParams {
    /// Fully reproducible greedy configuration.
    pub fn deterministic(seed: u64) -> Self {
        Self { temperature: 0.0, seed, deterministic: true, ..Self::default() }
    }
}

/// Replace `NaN` / `±inf` with finite sentinels.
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

/// Numerically stable softmax over the selected indices of `vals`.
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

/// Index of the largest value among `idx` (caller guarantees a non-empty set).
fn argmax(vals: &[f32], idx: &[usize]) -> usize {
    let mut best = match idx.first() {
        Some(&i) => i,
        None => return 0,
    };
    for &i in idx.iter().skip(1) {
        if vals[i] > vals[best] {
            best = i;
        }
    }
    best
}

/// Convenience wrapper: sample without any generation history.
pub fn sample_token(logits: &[f32], params: &SamplingParams, rng: &mut impl Rng) -> usize {
    sample(logits, params, rng, &[])
}

/// Sample one token from `logits`.
///
/// `history` is the list of token ids generated so far and drives the
/// repetition / frequency / presence penalties. The returned value is an
/// **index into `logits`** (which is the token id for a full-vocabulary logit
/// vector). Draws come exclusively from `rng`; seeding that RNG with
/// `params.seed` (as the engine does) makes the result reproducible.
pub fn sample(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut impl Rng,
    history: &[u32],
) -> usize {
    let n = logits.len();
    if n == 0 {
        return 0;
    }

    // 1. Work on a sanitized, mutable copy so penalties can be applied in place.
    let mut work: Vec<f32> = logits.iter().map(|&v| finite(v)).collect();

    // 2. Allowed-token mask. `force_tokens` is a whitelist; `bad_words` always bans.
    let forced: Vec<u32> = params
        .force_tokens
        .iter()
        .copied()
        .filter(|&id| (id as usize) < n)
        .collect();
    let mut allowed: Vec<bool> = vec![true; n];
    if !forced.is_empty() {
        for a in allowed.iter_mut() {
            *a = false;
        }
        for &id in &forced {
            allowed[id as usize] = true;
        }
    }
    for &id in &params.bad_words {
        if (id as usize) < n {
            allowed[id as usize] = false;
        }
    }
    // Defensive: never allow the constraints to remove every candidate.
    if !allowed.iter().any(|&a| a) {
        for a in allowed.iter_mut() {
            *a = true;
        }
    }

    // 3. History-based logit penalties.
    if params.repetition_penalty != 1.0
        || params.frequency_penalty != 0.0
        || params.presence_penalty != 0.0
    {
        let rep = if params.repetition_penalty.is_finite() && params.repetition_penalty > 0.0 {
            params.repetition_penalty
        } else {
            1.0
        };
        let freq = if params.frequency_penalty.is_finite() {
            params.frequency_penalty
        } else {
            0.0
        };
        let pres = if params.presence_penalty.is_finite() {
            params.presence_penalty
        } else {
            0.0
        };

        let mut counts: Vec<u32> = vec![0; n];
        for &id in history {
            if (id as usize) < n {
                counts[id as usize] += 1;
            }
        }
        for i in 0..n {
            let c = counts[i];
            if c == 0 {
                continue;
            }
            if i as u32 == EOS_TOKEN_ID && !params.penalize_eos {
                continue;
            }
            if rep != 1.0 {
                work[i] = if work[i] > 0.0 {
                    work[i] / rep
                } else {
                    work[i] * rep
                };
            }
            if freq != 0.0 {
                work[i] -= freq * c as f32;
            }
            if pres != 0.0 {
                work[i] -= pres;
            }
            work[i] = finite(work[i]);
        }
    }

    // 4. Initial candidate set.
    let mut candidates: Vec<usize> = (0..n).filter(|&i| allowed[i]).collect();

    // 5. Greedy path still honours the penalties and masks applied above.
    if params.temperature <= 0.0 {
        return argmax(&work, &candidates);
    }

    // 6. Temperature scaling.
    let temp = if params.temperature.is_finite() && params.temperature > 0.0 {
        params.temperature
    } else {
        1.0
    };
    for &i in &candidates {
        work[i] = finite(work[i] / temp);
    }

    // 7. top-k (order by logit, which is monotone in probability).
    if params.top_k > 0 && candidates.len() > params.top_k {
        candidates.sort_by(|&a, &b| work[b].partial_cmp(&work[a]).unwrap_or(Ordering::Equal));
        candidates.truncate(params.top_k);
    }
    candidates.sort_by(|&a, &b| work[b].partial_cmp(&work[a]).unwrap_or(Ordering::Equal));
    let mut probs = stable_softmax(&work, &candidates);

    // 8. top-p (nucleus): keep the shortest prefix reaching `top_p`.
    if params.top_p < 1.0 {
        let tp = if params.top_p.is_finite() && params.top_p > 0.0 {
            params.top_p
        } else {
            0.0
        };
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (k, &p) in probs.iter().enumerate() {
            cum += p;
            keep = k + 1;
            if cum >= tp {
                break;
            }
        }
        candidates.truncate(keep);
        probs.truncate(keep);
    }

    // 9. min-p: relative threshold versus the largest remaining probability.
    if params.min_p > 0.0 && params.min_p.is_finite() {
        if let Some(&max_p) = probs.first() {
            let threshold = params.min_p * max_p;
            let mut keep = 0usize;
            while keep < probs.len() && probs[keep] >= threshold {
                keep += 1;
            }
            let keep = keep.max(1);
            candidates.truncate(keep);
            probs.truncate(keep);
        }
    }

    // 10. typical-p: keep the tokens whose surprise is closest to the
    //     distribution's entropy until `typical_p` of the mass is covered.
    if params.typical_p > 0.0 && params.typical_p < 1.0 && params.typical_p.is_finite() {
        probs = stable_softmax(&work, &candidates);
        let entropy: f32 = -probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|&p| p * p.ln())
            .sum::<f32>();
        let mut order: Vec<(usize, f32)> = probs
            .iter()
            .enumerate()
            .map(|(k, &p)| (k, (p.max(PROB_EPS).ln() + entropy).abs()))
            .collect();
        order.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        let mut cum = 0.0f32;
        let mut picked: Vec<usize> = Vec::new();
        for (k, _) in order {
            picked.push(k);
            cum += probs[k];
            if cum >= params.typical_p {
                break;
            }
        }
        candidates = picked.into_iter().map(|k| candidates[k]).collect();
    }

    // 11. Final renormalized distribution and deterministic draw from `rng`.
    let final_probs = stable_softmax(&work, &candidates);
    let mut r = rng.gen::<f32>();
    if !r.is_finite() {
        r = 0.0;
    }
    let mut acc = 0.0f32;
    for (k, &p) in final_probs.iter().enumerate() {
        acc += p;
        if r < acc {
            return candidates[k];
        }
    }
    // Floating-point drift fallback.
    candidates.last().copied().unwrap_or(0)
}

/// Log-probabilities for the requested token ids, sorted by descending
/// probability. Returns `(token id, logprob, probability)`.
///
/// `top == 0` returns every requested id; otherwise at most `top` entries.
pub fn logprobs(logits: &[f32], ids: &[u32], top: usize) -> Vec<(u32, f32, f32)> {
    if logits.is_empty() || ids.is_empty() {
        return Vec::new();
    }
    let vals: Vec<f32> = logits.iter().map(|&v| finite(v)).collect();
    let max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = vals.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let (denom, log_sum_exp) = if sum.is_finite() && sum > 0.0 {
        (sum, max + sum.ln())
    } else {
        (0.0, 0.0)
    };

    let mut out: Vec<(u32, f32, f32)> = ids
        .iter()
        .map(|&id| {
            let i = id as usize;
            if i < vals.len() && denom > 0.0 {
                (id, vals[i] - log_sum_exp, exps[i] / denom)
            } else {
                (id, f32::NEG_INFINITY, 0.0)
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal))
            .then_with(|| a.0.cmp(&b.0))
    });
    if top > 0 && out.len() > top {
        out.truncate(top);
    }
    out
}

/// Decides whether generation should stop, based on ids and/or decoded text.
#[derive(Clone, Debug, Default)]
pub struct StopChecker {
    pub stop_ids: Vec<u32>,
    pub stop_strings: Vec<String>,
}

impl StopChecker {
    pub fn should_stop(&self, text: &str, last_token: u32, generated: &[u32]) -> bool {
        if self.stop_ids.contains(&last_token) {
            return true;
        }
        if generated
            .last()
            .map_or(false, |&id| self.stop_ids.contains(&id))
        {
            return true;
        }
        self.stop_strings
            .iter()
            .any(|s| !s.is_empty() && text.contains(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn test_greedy() {
        let logits = [0.1f32, 0.5, 0.3, 0.1];
        let mut params = SamplingParams::default();
        params.temperature = 0.0;
        let mut rng = StdRng::seed_from_u64(42);
        assert_eq!(sample(&logits, &params, &mut rng, &[]), 1);
        assert_eq!(sample_token(&logits, &params, &mut rng), 1);
    }

    #[test]
    fn test_top_k() {
        let logits = [0.1f32, 0.2, 0.3, 0.4, 0.5];
        let mut params = SamplingParams::default();
        params.temperature = 1.0;
        params.top_k = 2;
        params.top_p = 1.0;
        for seed in 0..50u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let token = sample(&logits, &params, &mut rng, &[]);
            assert!(token == 3 || token == 4, "unexpected token {token}");
        }
    }

    #[test]
    fn test_top_p_cutoff() {
        let logits = [0.0f32, 0.0, 50.0];
        let mut params = SamplingParams::default();
        params.temperature = 1.0;
        params.top_k = 0;
        params.top_p = 0.5;
        for seed in 0..20u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            assert_eq!(sample(&logits, &params, &mut rng, &[]), 2);
        }
    }

    #[test]
    fn test_min_p() {
        let logits = [0.0f32, 1.0];
        let mut params = SamplingParams::default();
        params.temperature = 1.0;
        params.top_k = 0;
        params.top_p = 1.0;
        params.min_p = 0.5;
        for seed in 0..50u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            assert_eq!(sample(&logits, &params, &mut rng, &[]), 1);
        }
        // With min-p disabled both tokens are reachable.
        params.min_p = 0.0;
        let mut seen = std::collections::HashSet::new();
        for seed in 0..200u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            seen.insert(sample(&logits, &params, &mut rng, &[]));
        }
        assert_eq!(seen.len(), 2);
    }

    #[test]
    fn test_repetition_penalty() {
        let logits = [1.0f32, 2.0];
        let mut params = SamplingParams::default();
        params.temperature = 0.0;
        params.repetition_penalty = 4.0;
        let mut rng = StdRng::seed_from_u64(0);
        assert_eq!(sample(&logits, &params, &mut rng, &[]), 1);
        // Seeing token 1: 2.0 / 4.0 = 0.5, which loses to token 0's 1.0.
        assert_eq!(sample(&logits, &params, &mut rng, &[1]), 0);
    }

    #[test]
    fn test_frequency_and_presence_penalty() {
        let logits = [1.0f32, 2.0];
        let mut params = SamplingParams::default();
        params.temperature = 0.0;
        let mut rng = StdRng::seed_from_u64(0);
        params.presence_penalty = 2.0;
        assert_eq!(sample(&logits, &params, &mut rng, &[1, 1]), 0);
        params.presence_penalty = 0.0;
        params.frequency_penalty = 3.0;
        assert_eq!(sample(&logits, &params, &mut rng, &[1, 1]), 0);
    }

    #[test]
    fn test_logprobs_sum_and_ordering() {
        let logits = [1.0f32, 2.0, 3.0];
        let ids = [0u32, 1, 2];
        let out = logprobs(&logits, &ids, 0);
        assert_eq!(out.len(), 3);
        let sum: f32 = out.iter().map(|t| t.2).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum = {sum}");
        assert_eq!(out[0].0, 2);
        assert_eq!(out[1].0, 1);
        assert_eq!(out[2].0, 0);
        for pair in out.windows(2) {
            assert!(pair[0].2 >= pair[1].2);
            assert!(pair[0].1 >= pair[1].1);
            assert!((pair[0].1 - pair[0].2.ln()).abs() < 1e-4);
        }
        let top1 = logprobs(&logits, &ids, 1);
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].0, 2);
    }

    #[test]
    fn test_stop_strings() {
        let checker = StopChecker {
            stop_ids: vec![7],
            stop_strings: vec!["</end>".to_string(), "STOP".to_string()],
        };
        assert!(checker.should_stop("hello STOP world", 3, &[3]));
        assert!(checker.should_stop("x </end>", 1, &[1]));
        assert!(checker.should_stop("no marker", 7, &[7]));
        assert!(!checker.should_stop("still going", 3, &[3, 4]));
    }

    #[test]
    fn test_empty_and_non_finite_defensive() {
        let mut rng = StdRng::seed_from_u64(1);
        let params = SamplingParams::default();
        assert_eq!(sample(&[], &params, &mut rng, &[]), 0);
        let mut greedy = SamplingParams::default();
        greedy.temperature = 0.0;
        let logits = [f32::NAN, f32::INFINITY, -1.0];
        assert_eq!(sample(&logits, &greedy, &mut rng, &[]), 1);
    }
}
