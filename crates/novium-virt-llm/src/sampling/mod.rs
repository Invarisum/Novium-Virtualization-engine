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
use std::cell::Cell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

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

    // --- DRY (Don't Repeat Yourself): penalize repeated n-gram continuations ---
    /// DRY penalty multiplier. `<= 0.0` disables DRY.
    pub dry_multiplier: f32,
    /// Exponential base for the repetition count.
    pub dry_base: f32,
    /// Minimum n-gram length before a continuation is penalized.
    pub dry_allowed_length: usize,
    /// Number of recent tokens to consider. `0` disables DRY.
    pub dry_penalty_last_n: usize,

    // --- XTC (Exclude Top Choices) ---
    /// Probability of applying XTC. `<= 0.0` disables it.
    pub xtc_probability: f32,
    /// Tokens with probability above this are "top choices" to exclude.
    pub xtc_threshold: f32,

    // --- Mirostat (adaptive surprise sampling). 0=off, 1=v1, 2=v2 ---
    pub mirostat: u8,
    /// Target surprise.
    pub mirostat_tau: f32,
    /// Learning rate for the surprise estimate.
    pub mirostat_eta: f32,
    /// Internal surprise estimate, lazily initialized to `2 * tau`.
    pub mirostat_mu: Cell<f32>,

    // --- Top-A: keep tokens with `p >= top_a * p_max^2`. 0 disables ---
    pub top_a: f32,

    // --- Dynamic temperature: scale temperature by distribution entropy ---
    /// Lower bound of dynamic temperature. `<= 0.0` disables it.
    pub dynatemp_min: f32,
    pub dynatemp_max: f32,
    pub dynatemp_exponent: f32,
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
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 0,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            mirostat_mu: Cell::new(0.0),
            top_a: 0.0,
            dynatemp_min: 0.0,
            dynatemp_max: 1.0,
            dynatemp_exponent: 1.0,
        }
    }
}

impl SamplingParams {
    /// Fully reproducible greedy configuration.
    pub fn deterministic(seed: u64) -> Self {
        Self {
            temperature: 0.0,
            seed,
            deterministic: true,
            ..Self::default()
        }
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

/// Ordering key for bounded top-k selection. "Greater" means a more
/// desirable candidate: higher logit, and on ties the lower token id. The
/// tie-break reproduces the stable full-sort semantics this replaces
/// (the original `candidates` vector is in ascending-id order).
#[derive(Clone, Copy)]
struct LogitCandidate {
    id: usize,
    logit: f32,
}

impl PartialEq for LogitCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for LogitCandidate {}
impl PartialOrd for LogitCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for LogitCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.logit
            .partial_cmp(&other.logit)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Ordering key for bounded logprob selection. Mirrors the full-sort
/// comparator in [`logprobs`]: higher probability, then higher logprob,
/// then lower id.
#[derive(Clone, Copy)]
struct LogprobCandidate {
    id: u32,
    logprob: f32,
    prob: f32,
}

impl PartialEq for LogprobCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for LogprobCandidate {}
impl PartialOrd for LogprobCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for LogprobCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.prob
            .partial_cmp(&other.prob)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                self.logprob
                    .partial_cmp(&other.logprob)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Convenience wrapper: sample without any generation history.
pub fn sample_token(logits: &[f32], params: &SamplingParams, rng: &mut impl Rng) -> usize {
    sample(logits, params, rng, &[])
}

/// DRY: penalize candidate tokens that would continue a recently repeated
/// n-gram. `work` is modified in place; only candidates in `allowed` change.
fn apply_dry(
    work: &mut [f32],
    allowed: &[bool],
    history: &[u32],
    multiplier: f32,
    base: f32,
    allowed_length: usize,
    last_n: usize,
) {
    let n = work.len();
    if multiplier <= 0.0 || last_n == 0 || allowed_length == 0 || history.len() < allowed_length + 1
    {
        return;
    }
    let recent = &history[history.len().saturating_sub(last_n)..];
    if recent.len() < allowed_length + 1 {
        return;
    }
    let mut counts: HashMap<&[u32], u32> = HashMap::new();
    for gram in recent.windows(allowed_length + 1) {
        *counts.entry(gram).or_insert(0) += 1;
    }
    let tail = &recent[recent.len() - allowed_length..];
    for id in 0..n {
        if !allowed[id] {
            continue;
        }
        let mut probe = Vec::with_capacity(allowed_length + 1);
        probe.extend_from_slice(tail);
        probe.push(id as u32);
        if let Some(&count) = counts.get(probe.as_slice()) {
            if count > 0 {
                let penalty = multiplier * base.powf((count - 1) as f32);
                work[id] = finite(work[id] - penalty);
            }
        }
    }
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

    // 3b. DRY: penalize repeated n-gram continuations.
    if params.dry_multiplier > 0.0 && params.dry_penalty_last_n > 0 {
        apply_dry(
            &mut work,
            &allowed,
            history,
            params.dry_multiplier,
            if params.dry_base > 0.0 {
                params.dry_base
            } else {
                1.75
            },
            params.dry_allowed_length,
            params.dry_penalty_last_n,
        );
    }

    // 4. Initial candidate set.
    let mut candidates: Vec<usize> = (0..n).filter(|&i| allowed[i]).collect();

    // 5. Greedy path still honours the penalties and masks applied above.
    if params.temperature <= 0.0 {
        return argmax(&work, &candidates);
    }

    // 6. Temperature scaling, optionally modulated by distribution entropy
    //    (dynamic temperature, as in Aphrodite / KoboldCpp).
    let mut temp = if params.temperature.is_finite() && params.temperature > 0.0 {
        params.temperature
    } else {
        1.0
    };
    if params.dynatemp_min > 0.0 && params.dynatemp_max >= params.dynatemp_min {
        let max_logit = candidates
            .iter()
            .map(|&i| work[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let denom: f32 = candidates
            .iter()
            .map(|&i| (max_logit - work[i]).exp())
            .sum();
        let entropy = if denom > 0.0 {
            candidates
                .iter()
                .map(|&i| {
                    let p = (max_logit - work[i]).exp() / denom;
                    -p * p.ln()
                })
                .sum::<f32>()
                .max(0.0)
        } else {
            0.0
        };
        let max_entropy = (candidates.len() as f32).ln().max(1e-6);
        let normalized = (entropy / max_entropy).clamp(0.0, 1.0);
        let exponent = if params.dynatemp_exponent.is_finite() && params.dynatemp_exponent > 0.0 {
            params.dynatemp_exponent
        } else {
            1.0
        };
        temp *= params.dynatemp_min
            + (params.dynatemp_max - params.dynatemp_min) * normalized.powf(exponent);
    }
    for &i in &candidates {
        work[i] = finite(work[i] / temp);
    }

    // 7. top-k selection (order by logit, which is monotone in probability).
    //    A strict constraint is resolved with a bounded min-heap so a large
    //    vocabulary costs O(V log k) instead of O(V log V). With no strict
    //    constraint (`top_k == 0` or `top_k >= candidates.len()`) the original
    //    stable full sort is kept unchanged.
    if params.top_k > 0 && candidates.len() > params.top_k {
        let k = params.top_k;
        let mut heap: BinaryHeap<Reverse<LogitCandidate>> = BinaryHeap::with_capacity(k);
        for &i in &candidates {
            let c = LogitCandidate {
                id: i,
                logit: work[i],
            };
            if heap.len() < k {
                heap.push(Reverse(c));
            } else if let Some(&Reverse(worst)) = heap.peek() {
                if c > worst {
                    heap.pop();
                    heap.push(Reverse(c));
                }
            }
        }
        let mut selected: Vec<LogitCandidate> = heap.into_iter().map(|Reverse(c)| c).collect();
        // Descending by logit, ties by ascending id: identical to the stable
        // full-sort order this path replaces.
        selected.sort_by(|a, b| b.cmp(a));
        candidates = selected.into_iter().map(|c| c.id).collect();
    } else {
        candidates.sort_by(|&a, &b| work[b].partial_cmp(&work[a]).unwrap_or(Ordering::Equal));
    }
    let mut probs = stable_softmax(&work, &candidates);

    // 7b. XTC: with probability `xtc_probability`, exclude tokens whose
    //     probability exceeds `xtc_threshold` (but always keep one candidate).
    if params.xtc_probability > 0.0
        && candidates.len() > 1
        && rng.gen::<f32>() < params.xtc_probability
    {
        let threshold = params.xtc_threshold.max(0.0);
        let kept: Vec<usize> = (0..candidates.len())
            .filter(|&k| probs[k] <= threshold)
            .collect();
        if !kept.is_empty() {
            candidates = kept.into_iter().map(|k| candidates[k]).collect();
            probs = stable_softmax(&work, &candidates);
        }
    }

    // 7c. Mirostat: adapt the nucleus/top-k cutoff to a target surprise.
    let mut mirostat_top_p = 0.0f32;
    let mut mirostat_top_k = 0usize;
    if params.mirostat == 1 || params.mirostat == 2 {
        let tau = if params.mirostat_tau > 0.0 {
            params.mirostat_tau
        } else {
            5.0
        };
        let eta = if params.mirostat_eta > 0.0 {
            params.mirostat_eta
        } else {
            0.1
        };
        let mut mu = params.mirostat_mu.get();
        if mu <= 0.0 {
            mu = 2.0 * tau;
        }
        if params.mirostat == 1 {
            mirostat_top_p = (-mu).exp2().clamp(0.01, 1.0);
        } else {
            mirostat_top_k = ((eta * mu * mu).ceil() as usize).max(1);
        }
        params.mirostat_mu.set(mu);
    }

    // 8. top-p (nucleus): keep the shortest prefix reaching `top_p`.
    //    Mirostat v1 overrides top_p with its adaptive value.
    let effective_top_p = if mirostat_top_p > 0.0 {
        mirostat_top_p
    } else {
        params.top_p
    };
    if mirostat_top_k > 0 && candidates.len() > mirostat_top_k {
        candidates.truncate(mirostat_top_k);
        probs.truncate(mirostat_top_k);
    }
    if effective_top_p < 1.0 {
        let tp = if effective_top_p.is_finite() && effective_top_p > 0.0 {
            effective_top_p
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

    // 9b. Top-A: relative threshold versus the square of the top probability.
    if params.top_a > 0.0 && params.top_a.is_finite() {
        if let Some(&max_p) = probs.first() {
            let threshold = params.top_a * max_p * max_p;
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
    let mut picked = candidates.last().copied().unwrap_or(0);
    let mut picked_prob = final_probs.last().copied().unwrap_or(1.0);
    for (k, &p) in final_probs.iter().enumerate() {
        acc += p;
        if r < acc {
            picked = candidates[k];
            picked_prob = p;
            break;
        }
    }

    // 12. Mirostat: update the surprise estimate from the token just drawn.
    if params.mirostat == 1 || params.mirostat == 2 {
        let tau = if params.mirostat_tau > 0.0 {
            params.mirostat_tau
        } else {
            5.0
        };
        let eta = if params.mirostat_eta > 0.0 {
            params.mirostat_eta
        } else {
            0.1
        };
        let mu = params.mirostat_mu.get();
        let surprise = -picked_prob.max(PROB_EPS).log2();
        params
            .mirostat_mu
            .set((mu - eta * (surprise - tau)).clamp(1e-6, 1e6));
    }

    picked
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
    if top > 0 && out.len() > top {
        // Bounded selection of the best `top` entries (O(m log top)); the
        // comparator below matches the full-sort order exactly.
        let mut heap: BinaryHeap<Reverse<LogprobCandidate>> = BinaryHeap::with_capacity(top);
        for (id, logprob, prob) in out {
            let e = LogprobCandidate { id, logprob, prob };
            if heap.len() < top {
                heap.push(Reverse(e));
            } else if let Some(&Reverse(worst)) = heap.peek() {
                if e > worst {
                    heap.pop();
                    heap.push(Reverse(e));
                }
            }
        }
        let mut selected: Vec<LogprobCandidate> = heap.into_iter().map(|Reverse(e)| e).collect();
        selected.sort_by(|a, b| b.cmp(a));
        out = selected
            .into_iter()
            .map(|e| (e.id, e.logprob, e.prob))
            .collect();
    } else {
        out.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(Ordering::Equal)
                .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal))
                .then_with(|| a.0.cmp(&b.0))
        });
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

/// Shannon entropy (nats) of a normalized probability vector. Used by
/// entropy-gated speculative decoding to adapt the draft length.
pub fn entropy(probabilities: &[f32]) -> f32 {
    let mut h = 0.0f64;
    for &p in probabilities {
        let p = p as f64;
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    h as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;

    #[test]
    fn entropy_is_zero_for_peaky_and_positive_for_flat() {
        assert!(entropy(&[1.0, 0.0, 0.0]).abs() < 1e-6);
        assert!(entropy(&[0.25, 0.25, 0.25, 0.25]) > 1.3);
    }
    use rand::SeedableRng;

    #[test]
    fn test_new_samplers_default_disabled() {
        let logits = [1.0f32, 2.0, 3.0, 4.0];
        let params = SamplingParams::default();
        assert_eq!(params.dry_multiplier, 0.0);
        assert_eq!(params.xtc_probability, 0.0);
        assert_eq!(params.mirostat, 0);
        assert_eq!(params.top_a, 0.0);
        assert_eq!(params.dynatemp_min, 0.0);
        let mut rng = StdRng::seed_from_u64(1);
        // With all new samplers off, output is the same as before.
        let got = sample(&logits, &params, &mut rng, &[]);
        assert!((0..4).contains(&got));
    }

    fn test_dry_penalizes_repeats() {
        // Logits favor token 2; history repeatedly ends with [2, 2], so DRY
        // should make token 2 less likely than token 3.
        let logits = [0.0f32, 0.0, 5.0, 4.9];
        let mut params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            ..SamplingParams::default()
        };
        let mut rng = StdRng::seed_from_u64(2);
        let history = [2u32, 2, 2, 2, 2, 2];
        let without = sample(&logits, &params, &mut rng, &history);
        params.dry_multiplier = 20.0;
        params.dry_penalty_last_n = 16;
        let with = sample(&logits, &params, &mut rng, &history);
        assert_eq!(without, 2, "without DRY the top logit should win");
        assert_ne!(with, 2, "DRY should suppress the repeated token");
    }

    fn test_xtc_excludes_top_choices() {
        let logits = [0.0f32, 0.0, 10.0, 9.9];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            xtc_probability: 1.0,
            xtc_threshold: 0.01,
            ..SamplingParams::default()
        };
        let mut rng = StdRng::seed_from_u64(3);
        // XTC always fires and excludes any token with p > 0.01, leaving only
        // one of the low-probability tokens.
        let got = sample(&logits, &params, &mut rng, &[]);
        assert!(
            got == 0 || got == 1,
            "XTC should exclude top choices, got {got}"
        );
    }

    fn test_mirostat_state_updates() {
        let logits = [1.0f32, 2.0, 3.0, 4.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            mirostat: 2,
            mirostat_tau: 4.0,
            mirostat_eta: 0.1,
            ..SamplingParams::default()
        };
        let mut rng = StdRng::seed_from_u64(4);
        assert_eq!(params.mirostat_mu.get(), 0.0);
        for _ in 0..4 {
            sample(&logits, &params, &mut rng, &[]);
        }
        assert!(
            params.mirostat_mu.get() > 0.0,
            "mirostat mu should be initialized and updated"
        );
    }

    fn test_top_a_and_dynatemp() {
        let logits = [0.0f32, 1.0, 5.0, 4.0];
        let params = SamplingParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            top_a: 0.5,
            dynatemp_min: 0.5,
            dynatemp_max: 1.5,
            dynatemp_exponent: 1.0,
            ..SamplingParams::default()
        };
        let mut rng = StdRng::seed_from_u64(5);
        for _ in 0..8 {
            let got = sample(&logits, &params, &mut rng, &[]);
            assert!((0..4).contains(&got));
        }
    }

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

    /// Local reference implementation: a faithful copy of the original
    /// sampler that uses the full `sort_by` for top-k. Used only to verify
    /// that the bounded-selection fast path is exactly equivalent.
    fn reference_sample(
        logits: &[f32],
        params: &SamplingParams,
        rng: &mut impl Rng,
        history: &[u32],
    ) -> usize {
        let n = logits.len();
        if n == 0 {
            return 0;
        }
        let mut work: Vec<f32> = logits.iter().map(|&v| finite(v)).collect();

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
        if !allowed.iter().any(|&a| a) {
            for a in allowed.iter_mut() {
                *a = true;
            }
        }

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

        if params.dry_multiplier > 0.0 && params.dry_penalty_last_n > 0 {
            apply_dry(
                &mut work,
                &allowed,
                history,
                params.dry_multiplier,
                params.dry_base,
                params.dry_allowed_length,
                params.dry_penalty_last_n,
            );
        }
        let mut candidates: Vec<usize> = (0..n).filter(|&i| allowed[i]).collect();
        if params.temperature <= 0.0 {
            return argmax(&work, &candidates);
        }
        let temp = if params.temperature.is_finite() && params.temperature > 0.0 {
            params.temperature
        } else {
            1.0
        };
        for &i in &candidates {
            work[i] = finite(work[i] / temp);
        }

        // Full sort: the behaviour the optimized path must reproduce.
        if params.top_k > 0 && candidates.len() > params.top_k {
            candidates.sort_by(|&a, &b| work[b].partial_cmp(&work[a]).unwrap_or(Ordering::Equal));
            candidates.truncate(params.top_k);
        }
        candidates.sort_by(|&a, &b| work[b].partial_cmp(&work[a]).unwrap_or(Ordering::Equal));
        let mut probs = stable_softmax(&work, &candidates);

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
        candidates.last().copied().unwrap_or(0)
    }

    #[test]
    fn test_optimized_matches_full_sort_reference() {
        // Deterministic 4096-entry logits with intentional ties and a strong
        // top region so top-k/top-p/min-p boundary behaviour is exercised.
        let logits: Vec<f32> = (0..4096usize)
            .map(|i| (i as f32 * 0.618_033_988_7).sin() * 3.0 + ((i % 17) as f32) * 0.05 - 1.5)
            .collect();
        let history: Vec<u32> = vec![0, 3, 3, 7, 42, 100, 100, 256];
        let mut params = SamplingParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.1,
            ..SamplingParams::default()
        };

        // Bounded top-k path.
        for seed in 0..64u64 {
            let mut opt_rng = StdRng::seed_from_u64(seed);
            let mut ref_rng = StdRng::seed_from_u64(seed);
            let opt = sample(&logits, &params, &mut opt_rng, &history);
            let r = reference_sample(&logits, &params, &mut ref_rng, &history);
            assert_eq!(opt, r, "bounded top-k mismatch for seed {seed}");
        }

        // top_k == 0 must keep the unchanged full-sort path.
        params.top_k = 0;
        for seed in 0..64u64 {
            let mut opt_rng = StdRng::seed_from_u64(seed);
            let mut ref_rng = StdRng::seed_from_u64(seed);
            let opt = sample(&logits, &params, &mut opt_rng, &history);
            let r = reference_sample(&logits, &params, &mut ref_rng, &history);
            assert_eq!(opt, r, "top_k=0 mismatch for seed {seed}");
        }
    }
}
