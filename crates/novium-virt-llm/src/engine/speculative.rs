//! Speculative decoding: a small draft model proposes γ tokens and the target
//! model verifies them in a single pass.
//!
//! KV invariant: after every round, both the target's and the draft's KV tables
//! for their request contain **exactly the committed prefix** (prompt +
//! generated tokens) at positions `0..committed_len`. Rejected / speculative
//! suffix tokens are discarded with `PagedKvStore::truncate_request` instead of
//! replaying the whole prefix. Only the short committed tail (at most γ+1
//! tokens) is re-forwarded to restore each engine's hidden state, so positions
//! stay monotonic and consistent with the cached block indices.
//!
//! Two refinements over the basic scheme:
//! * **Adaptive γ**: an acceptance-rate EMA grows γ when the draft is reliable
//!   and shrinks it when proposals are usually rejected.
//! * **Batched verification**: when γ > 1 and `use_batched_verify` is set, all
//!   drafted tokens are verified in one `InferenceEngine::decode_batch` call
//!   instead of γ sequential target forwards. Any failure falls back to the
//!   original sequential verifier.

use super::ngram::NgramTable;
use super::{DecodeItem, InferenceEngine};
use crate::graph::softmax;
use crate::sampling::sample;
use anyhow::{bail, Result};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct SpeculativeConfig {
    /// Starting number of tokens the draft proposes per round. Kept as the
    /// user-facing value but adjusted adaptively during decoding.
    pub gamma: usize,
    /// Floor for adaptive γ (always ≥ 1).
    pub min_gamma: usize,
    /// Ceiling for adaptive γ.
    pub max_gamma: usize,
    /// Seed value for γ; matches `gamma`'s default for fresh runs/tooling.
    pub initial_gamma: usize,
    /// Acceptance-rate target driving the adaptive γ controller.
    pub acceptance_target: f32,
    /// Verify drafted tokens in one `decode_batch` call when γ > 1.
    pub use_batched_verify: bool,
    /// Grow γ on low-entropy (predictable) spans, shrink on high-entropy ones.
    pub entropy_gate: bool,
    /// Entropy below this (nats) grows γ.
    pub entropy_low: f32,
    /// Entropy above this (nats) shrinks γ.
    pub entropy_high: f32,
    /// Use an n-gram drafter instead of a separate draft model. N-gram
    /// proposals are essentially free on CPU (a hash lookup), unlike a draft
    /// model which must run its own 150k-vocab head per token. In the
    /// draft-model path this enables the suffix `NgramTable` override.
    pub use_ngram: bool,
    /// Suffix length for the `NgramTable` override in the draft-model path.
    pub ngram_order: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    /// Number of previous tokens used as the n-gram key (`NgramDrafter`).
    pub ngram_size: usize,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            gamma: 4,
            min_gamma: 1,
            max_gamma: 8,
            initial_gamma: 4,
            acceptance_target: 0.6,
            use_batched_verify: true,
            entropy_gate: true,
            entropy_low: 0.5,
            entropy_high: 2.0,
            use_ngram: false,
            ngram_order: 3,
            max_tokens: 64,
            temperature: 0.0,
            ngram_size: 3,
        }
    }
}

/// Accumulators and running acceptance EMA for a speculative decode run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpeculativeStats {
    /// Draft tokens proposed across all rounds.
    pub proposed: u64,
    /// Draft tokens accepted by the target across all rounds.
    pub accepted: u64,
    /// Number of verification rounds.
    pub rounds: u64,
    /// Exponentially-weighted acceptance rate (in `[0, 1]`).
    pub ema_acceptance: f32,
}

/// Clamp γ into the configured `[min_gamma, max_gamma]` range (with a floor of 1).
pub fn clamp_gamma(gamma: usize, cfg: &SpeculativeConfig) -> usize {
    let lo = cfg.min_gamma.max(1);
    let hi = cfg.max_gamma.max(lo);
    gamma.clamp(lo, hi)
}

/// Fold one acceptance rate into an EMA, keeping both inputs/output in `[0, 1]`.
/// `ema = 0.8 * ema + 0.2 * rate`.
pub fn update_ema(ema: f32, rate: f32) -> f32 {
    let ema = ema.clamp(0.0, 1.0);
    let rate = rate.clamp(0.0, 1.0);
    (0.8 * ema + 0.2 * rate).clamp(0.0, 1.0)
}

/// Adaptive γ update: grow by one when the EMA is above the target, shrink by
/// one when it falls below half the target, otherwise hold. Always clamped.
pub fn update_gamma(gamma: usize, ema: f32, cfg: &SpeculativeConfig) -> usize {
    let lo = cfg.min_gamma.max(1);
    let hi = cfg.max_gamma.max(lo);
    let gamma = gamma.clamp(lo, hi);
    if ema > cfg.acceptance_target {
        (gamma + 1).min(hi)
    } else if ema < cfg.acceptance_target * 0.5 {
        gamma.saturating_sub(1).max(lo)
    } else {
        gamma
    }
}

/// Entropy-gated γ adjustment: predictable spans allow longer drafts,
/// uncertain spans fall back toward the minimum draft length.
pub fn gamma_for_entropy(gamma: usize, entropy: f32, cfg: &SpeculativeConfig) -> usize {
    if !cfg.entropy_gate {
        return gamma;
    }
    let lo = cfg.min_gamma.max(1);
    let hi = cfg.max_gamma.max(lo);
    let gamma = gamma.clamp(lo, hi);
    if entropy < cfg.entropy_low {
        (gamma + 1).min(hi)
    } else if entropy > cfg.entropy_high {
        gamma.saturating_sub(1).max(lo)
    } else {
        gamma
    }
}

/// Pure helper: build a [`SpeculativeStats`] snapshot from cumulative counters
/// and the running EMA, folding `accepted / proposed` into `ema` once.
pub fn stats(ema: f32, accepted: u64, proposed: u64, rounds: u64) -> SpeculativeStats {
    let rate = acceptance_stats(accepted.min(proposed) as usize, proposed as usize);
    SpeculativeStats {
        proposed,
        accepted,
        rounds,
        ema_acceptance: update_ema(ema, rate),
    }
}

/// Fill `engine`'s KV table with `tokens` from position 0 and return the hidden
/// state at the final token. This is the *only* full prefill; the decode loop
/// never replays the committed prefix.
fn prefill_prompt(engine: &mut InferenceEngine, tokens: &[u32]) -> Result<Vec<f32>> {
    let req_id = engine.req_id;
    engine.kv_store.reset_request(req_id)?;
    engine.reset_decode_caches(req_id);
    let dim = engine.model.config().embedding_dim;
    let mut hidden = vec![0.0f32; dim];
    for (pos, &tok) in tokens.iter().enumerate() {
        hidden = engine.forward_transformer(tok, pos, req_id)?;
    }
    Ok(hidden)
}

/// Sample one token from the logits of an already computed hidden state.
fn sample_from_hidden(engine: &mut InferenceEngine, hidden: &[f32], history: &[u32]) -> u32 {
    let mut logits = engine.logits(hidden);
    softmax(&mut logits);
    sample(&logits, &engine.params, &mut engine.rng, history) as u32
}

/// Have `engine` propose up to `gamma` tokens starting at `base_pos`.
/// `last_hidden` is the hidden state at `base_pos - 1`. Returns each token
/// together with the hidden state produced by forwarding it, so the caller can
/// resume after an accepted prefix without re-running those forward passes.
fn propose(
    engine: &mut InferenceEngine,
    last_hidden: &[f32],
    base_pos: usize,
    gamma: usize,
    history: &[u32],
) -> Result<Vec<(u32, Vec<f32>)>> {
    let mut hidden = last_hidden.to_vec();
    let mut out = Vec::with_capacity(gamma);
    let req_id = engine.req_id;
    for i in 0..gamma {
        let tok = sample_from_hidden(engine, &hidden, history);
        hidden = engine.forward_transformer(tok, base_pos + i, req_id)?;
        out.push((tok, hidden.clone()));
    }
    Ok(out)
}

/// Convenience draft helper: fill `engine` with `prompt` and propose `gamma`
/// continuation tokens.
pub fn draft_tokens(
    engine: &mut InferenceEngine,
    prompt: &[u32],
    gamma: usize,
) -> Result<Vec<u32>> {
    let hidden = prefill_prompt(engine, prompt)?;
    Ok(propose(engine, &hidden, prompt.len(), gamma, prompt)?
        .into_iter()
        .map(|(tok, _)| tok)
        .collect())
}

pub fn acceptance_stats(accepted: usize, proposed: usize) -> f32 {
    if proposed == 0 {
        0.0
    } else {
        accepted.min(proposed) as f32 / proposed as f32
    }
}

/// Lightweight n-gram drafter: maps a context of the last `n` token IDs to the
/// tokens that historically followed it. Built from the prompt and all
/// committed output — no separate model, no hidden states, no GPU/NPU kernels.
#[derive(Debug)]
pub struct NgramDrafter {
    n: usize,
    table: HashMap<u64, Vec<u32>>,
    cursors: HashMap<u64, usize>,
    seen: usize,
}

impl NgramDrafter {
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(1),
            table: HashMap::new(),
            cursors: HashMap::new(),
            seen: 0,
        }
    }

    /// Stable FNV-1a hash of a token slice (same across processes).
    fn hash(tokens: &[u32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &t in tokens {
            h ^= t as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Feed a token sequence, recording every `(last n tokens) -> next` pair.
    pub fn observe(&mut self, tokens: &[u32]) {
        for w in tokens.windows(self.n + 1) {
            let key = Self::hash(&w[..self.n]);
            let next = w[self.n];
            let entry = self.table.entry(key).or_default();
            if !entry.contains(&next) {
                entry.push(next);
            }
        }
        self.seen += tokens.len();
    }

    /// Propose up to `gamma` continuations for the current history. Multiple
    /// known continuations are cycled round-robin across rounds so the target
    /// gets a chance to accept each one.
    pub fn propose(&mut self, history: &[u32], gamma: usize) -> Vec<u32> {
        if history.len() < self.n {
            return Vec::new();
        }
        let key = Self::hash(&history[history.len() - self.n..]);
        let Some(options) = self.table.get(&key) else {
            return Vec::new();
        };
        if options.is_empty() {
            return Vec::new();
        }
        let cursor = self.cursors.entry(key).or_insert(0);
        let start = *cursor % options.len();
        let mut out = Vec::with_capacity(gamma);
        for i in 0..gamma {
            out.push(options[(start + i) % options.len()]);
        }
        *cursor = cursor.wrapping_add(1);
        out
    }

    pub fn entries(&self) -> usize {
        self.table.len()
    }
    pub fn seen(&self) -> usize {
        self.seen
    }
}

/// N-gram speculative decoding. Uses no draft model: proposals come from an
/// [`NgramDrafter`], verification uses the target exactly as in the draft-model
/// path. When there is no n-gram match, one token is sampled directly from the
/// target (so the method always makes progress).
pub fn ngram_speculative_decode_with_stats(
    target: &mut InferenceEngine,
    prompt: &[u32],
    config: &SpeculativeConfig,
) -> Result<(Vec<u32>, SpeculativeStats)> {
    target.params.temperature = config.temperature;
    let req = target.req_id;
    let mut target_hidden = prefill_prompt(target, prompt)?;
    let mut prefix: Vec<u32> = prompt.to_vec();
    let mut generated: Vec<u32> = Vec::new();

    let mut drafter = NgramDrafter::new(config.ngram_size);
    drafter.observe(prompt);

    let mut gamma = clamp_gamma(config.gamma, config);
    let mut ema = config.acceptance_target.clamp(0.0, 1.0);
    let mut proposed_total = 0u64;
    let mut accepted_total = 0u64;
    let mut rounds = 0u64;

    while generated.len() < config.max_tokens {
        let base_pos = prefix.len();
        let drafted = drafter.propose(&prefix, gamma);

        if drafted.is_empty() {
            // Cold start / no match: sample one token straight from the target.
            let tok = sample_from_hidden(target, &target_hidden, &prefix);
            target_hidden = target.forward_transformer(tok, base_pos, req)?;
            prefix.push(tok);
            generated.push(tok);
            drafter.observe(&prefix);
            if target.tokenizer.is_special(tok) {
                break;
            }
            continue;
        }

        let (emitted, accepted, hidden) = if config.use_batched_verify && drafted.len() > 1 {
            match verify_batched(target, &target_hidden, &drafted, base_pos, req, &prefix) {
                Ok(v) => v,
                Err(_) => {
                    let _ = target.kv_store.truncate_request(req, base_pos);
                    target.reset_decode_caches(req);
                    verify_sequential(target, &target_hidden, &drafted, base_pos, req, &prefix)?
                }
            }
        } else {
            verify_sequential(target, &target_hidden, &drafted, base_pos, req, &prefix)?
        };

        rounds += 1;
        proposed_total += drafted.len() as u64;
        accepted_total += accepted as u64;
        ema = update_ema(ema, acceptance_stats(accepted, drafted.len()));
        gamma = update_gamma(gamma, ema, config);

        let mut stop = false;
        for tok in &emitted {
            if generated.len() >= config.max_tokens {
                break;
            }
            generated.push(*tok);
            prefix.push(*tok);
            if target.tokenizer.is_special(*tok) {
                stop = true;
                break;
            }
        }
        let committed_len = prefix.len();
        target.kv_store.truncate_request(req, committed_len)?;
        target.reset_decode_caches(req);

        let mut th = hidden;
        for pos in (base_pos + accepted)..committed_len {
            th = target.forward_transformer(prefix[pos], pos, req)?;
        }
        target_hidden = th;
        drafter.observe(&prefix);
        if stop {
            break;
        }
    }

    Ok((
        generated,
        SpeculativeStats {
            proposed: proposed_total,
            accepted: accepted_total,
            rounds,
            ema_acceptance: ema,
        },
    ))
}

/// Auto-select the drafter based on `config.use_ngram`. This is the entry point
/// callers should use for hybrid speculation.
pub fn speculative_decode_auto(
    target: &mut InferenceEngine,
    draft: &mut InferenceEngine,
    prompt: &[u32],
    config: &SpeculativeConfig,
) -> Result<(Vec<u32>, SpeculativeStats)> {
    if config.use_ngram {
        ngram_speculative_decode_with_stats(target, prompt, config)
    } else {
        speculative_decode_with_stats(target, draft, prompt, config)
    }
}

/// Sequential target verification (the original path). The target predicts each
/// drafted token from the carried hidden state, stopping at the first rejection.
/// Returns the emitted tail, the number of accepted drafted tokens, and the
/// hidden state at the last position the target wrote to KV.
fn verify_sequential(
    target: &mut InferenceEngine,
    last_hidden: &[f32],
    drafted: &[u32],
    base_pos: usize,
    req_id: u64,
    prefix: &[u32],
) -> Result<(Vec<u32>, usize, Vec<f32>)> {
    let mut hidden = last_hidden.to_vec();
    let mut emitted = Vec::with_capacity(drafted.len() + 1);
    let mut accepted = 0usize;
    let mut rejected = false;
    for &tok in drafted {
        let prediction = sample_from_hidden(target, &hidden, prefix);
        if prediction == tok {
            emitted.push(tok);
            hidden = target.forward_transformer(tok, base_pos + accepted, req_id)?;
            accepted += 1;
        } else {
            // Correction token: emitted but not yet written to any KV.
            emitted.push(prediction);
            rejected = true;
            break;
        }
    }
    if !rejected {
        // Bonus token on a perfect match; also not yet written to KV.
        emitted.push(sample_from_hidden(target, &hidden, prefix));
    }
    Ok((emitted, accepted, hidden))
}

/// Batched target verification via `InferenceEngine::decode_batch`.
///
/// One `DecodeItem` is built per drafted token at `pos = base_pos + i`. Because
/// `decode_batch` processes items in order and each item writes its K/V before
/// attending, item `i` sees the correct context `0..=base_pos+i` and returns the
/// target's prediction for position `base_pos+i+1`. We therefore compare
/// `next[i-1]` with `drafted[i]` (and compute the very first prediction directly
/// from `last_hidden`, which needs no KV).
fn verify_batched(
    target: &mut InferenceEngine,
    last_hidden: &[f32],
    drafted: &[u32],
    base_pos: usize,
    req_id: u64,
    prefix: &[u32],
) -> Result<(Vec<u32>, usize, Vec<f32>)> {
    let n = drafted.len();
    if n == 0 {
        return Ok((Vec::new(), 0, last_hidden.to_vec()));
    }

    // First drafted token is predicted from the already-materialised hidden
    // state at base_pos - 1; this costs no KV write.
    let first = sample_from_hidden(target, last_hidden, prefix);

    let hidden_sink = std::sync::Arc::new(std::sync::Mutex::new(vec![None; n]));
    let mut items = Vec::with_capacity(n);
    for (i, &tok) in drafted.iter().enumerate() {
        items.push(DecodeItem {
            req_id,
            token: tok,
            pos: base_pos + i,
            guided: None,
            hidden_out: Some(hidden_sink.clone()),
            hidden_index: i,
            // Use the committed prefix as sampling history to match the
            // sequential verifier's sampling context exactly.
            history: prefix.to_vec(),
            params: target.params.clone(),
        });
    }
    let next = target.decode_batch(&mut items)?;
    if next.len() != n {
        bail!(
            "decode_batch returned {} tokens, expected {}",
            next.len(),
            n
        );
    }

    let mut emitted = Vec::with_capacity(n + 1);
    let mut accepted = 0usize;
    let mut rejected = false;
    for i in 0..n {
        let prediction = if i == 0 { first } else { next[i - 1] };
        if prediction == drafted[i] {
            emitted.push(drafted[i]);
            accepted += 1;
        } else {
            // Correction token (the target's prediction at the rejected slot).
            emitted.push(prediction);
            rejected = true;
            break;
        }
    }
    if !rejected {
        // All drafted tokens matched: the final batch item supplies the bonus.
        emitted.push(next[n - 1]);
    }

    // Hidden states for the accepted prefix came free from `decode_batch` via
    // the side channel — no re-forwarding of accepted tokens is needed.
    let hidden = if accepted > 0 {
        hidden_sink
            .lock()
            .ok()
            .and_then(|sink| sink.get(accepted - 1).and_then(|h| h.clone()))
            .unwrap_or_else(|| last_hidden.to_vec())
    } else {
        last_hidden.to_vec()
    };
    Ok((emitted, accepted, hidden))
}

pub fn speculative_decode(
    target: &mut InferenceEngine,
    draft: &mut InferenceEngine,
    prompt: &[u32],
    config: &SpeculativeConfig,
) -> Result<Vec<u32>> {
    speculative_decode_with_stats(target, draft, prompt, config).map(|(tokens, _)| tokens)
}

/// Like [`speculative_decode`], but also returns the final acceptance counters
/// and EMA so callers can observe how the adaptive controller behaved.
pub fn speculative_decode_with_stats(
    target: &mut InferenceEngine,
    draft: &mut InferenceEngine,
    prompt: &[u32],
    config: &SpeculativeConfig,
) -> Result<(Vec<u32>, SpeculativeStats)> {
    target.params.temperature = config.temperature;
    draft.params.temperature = config.temperature;

    let target_req = target.req_id;
    let draft_req = draft.req_id;

    // One-time prefill of the prompt into both independent KV caches.
    let mut target_hidden = prefill_prompt(target, prompt)?;
    let mut draft_hidden = prefill_prompt(draft, prompt)?;

    let mut prefix: Vec<u32> = prompt.to_vec();
    let mut generated: Vec<u32> = Vec::new();
    let mut ngram = if config.use_ngram {
        Some(NgramTable::build(prompt, config.ngram_order))
    } else {
        None
    };

    // Next KV write position for each engine. At the start of every round both
    // equal `prefix.len()`: each cache holds exactly the committed prefix.
    let mut target_pos = prefix.len();
    let mut draft_pos = prefix.len();

    // Adaptive-state. The EMA starts neutral at the target rate so an unusually
    // good/bad first round does not immediately bias γ.
    let mut gamma = clamp_gamma(config.gamma, config);
    let mut ema = config.acceptance_target.clamp(0.0, 1.0);
    let mut proposed_total = 0u64;
    let mut accepted_total = 0u64;
    let mut rounds = 0u64;

    while generated.len() < config.max_tokens {
        let base_pos = prefix.len();
        debug_assert_eq!(base_pos, target_pos);
        debug_assert_eq!(base_pos, draft_pos);

        if config.entropy_gate {
            let mut logits = target.logits(&target_hidden);
            softmax(&mut logits);
            gamma = gamma_for_entropy(gamma, crate::sampling::entropy(&logits), config);
        }

        // The draft writes all γ proposals (including soon-to-be-rejected ones)
        // into its KV table at base_pos..base_pos+γ, and returns the hidden state
        // after each one so accepted prefixes never need re-forwarding.
        let draft_proposals = propose(draft, &draft_hidden, draft_pos, gamma, &prefix)?;
        let mut drafted: Vec<u32> = draft_proposals.iter().map(|(t, _)| *t).collect();
        // The suffix n-gram table can override the draft model's proposals with
        // tokens learned from the committed prefix (zero-cost drafting).
        let mut ngram_override = false;
        if let Some(table) = &ngram {
            let candidate = table.propose(&prefix, gamma);
            if !candidate.is_empty() {
                drafted = candidate;
                ngram_override = true;
            }
        }
        if std::env::var_os("NVE_SPEC_DEBUG").is_some() {
            eprintln!(
                "SPEC round={} base={} gamma={} drafted={:?}",
                rounds, base_pos, gamma, drafted
            );
        }

        // Target verification: batched when enabled and γ > 1, with a safe
        // fallback to the original sequential sweep.
        let (emitted, accepted, hidden) = if config.use_batched_verify && drafted.len() > 1 {
            match verify_batched(
                target,
                &target_hidden,
                &drafted,
                base_pos,
                target_req,
                &prefix,
            ) {
                Ok(v) => v,
                Err(_) => {
                    // A failed decode_batch may have left speculative K/V behind;
                    // drop it before falling back to the sequential verifier.
                    let _ = target.kv_store.truncate_request(target_req, base_pos);
                    target.reset_decode_caches(target_req);
                    verify_sequential(
                        target,
                        &target_hidden,
                        &drafted,
                        base_pos,
                        target_req,
                        &prefix,
                    )?
                }
            }
        } else {
            verify_sequential(
                target,
                &target_hidden,
                &drafted,
                base_pos,
                target_req,
                &prefix,
            )?
        };

        if std::env::var_os("NVE_SPEC_DEBUG").is_some() {
            eprintln!(
                "SPEC round={} emitted={:?} accepted={} hidden0={:.3}",
                rounds, emitted, accepted, hidden[0]
            );
        }

        // Update acceptance EMA and adapt γ for the next round.
        rounds += 1;
        proposed_total += drafted.len() as u64;
        accepted_total += accepted as u64;
        ema = update_ema(ema, acceptance_stats(accepted, drafted.len()));
        gamma = update_gamma(gamma, ema, config);

        // Commit as many emitted tokens as the budget / EOS allows.
        let mut stop = false;
        for tok in &emitted {
            let tok = *tok;
            if generated.len() >= config.max_tokens {
                break;
            }
            generated.push(tok);
            if let Some(table) = &mut ngram {
                table.observe(&prefix, tok);
            }
            prefix.push(tok);
            if target.tokenizer.is_special(tok) || draft.tokenizer.is_special(tok) {
                stop = true;
                break;
            }
        }
        let committed_len = prefix.len();

        // Reconcile both caches to the committed prefix. `truncate_request`
        // takes a *token* count (it keeps ceil(tokens / 8) blocks per layer)
        // and frees every block beyond it, dropping all rejected / speculative
        // KV. No prefix replay is performed. Remaining positions are exactly
        // the committed ones, so the next round resumes at the rejected slot.
        target
            .kv_store
            .truncate_request(target_req, committed_len)?;
        target.reset_decode_caches(target_req);
        draft.kv_store.truncate_request(draft_req, committed_len)?;
        draft.reset_decode_caches(draft_req);
        target_pos = committed_len;
        draft_pos = committed_len;

        // Re-forward only the short committed tail [base_pos, committed_len).
        // This materialises the correction/bonus token's KV at the right slot
        // (overwriting the stale rejected token the draft wrote there) and
        // restores each engine's hidden state at committed_len - 1 for the
        // next round. The target already wrote the `accepted` matched tokens
        // during verification, so only its unwritten tail needs forwarding.
        let mut th = hidden;
        for pos in (base_pos + accepted)..committed_len {
            th = target.forward_transformer(prefix[pos], pos, target_req)?;
        }
        target_hidden = th;

        // The draft already forwarded every accepted token in `propose`; its
        // hidden state after the last accepted one is cached in `draft_proposals`.
        // Only the single correction/bonus token at base_pos+accepted is new.
        // When the n-gram table overrode the proposals, the cached hidden states
        // belong to the draft model's (discarded) tokens, so replay the whole
        // committed tail through the draft instead.
        let mut dh = if !ngram_override && accepted > 0 {
            draft_proposals[accepted - 1].1.clone()
        } else {
            draft_hidden
        };
        let replay_from = if ngram_override {
            base_pos
        } else {
            base_pos + accepted
        };
        for pos in replay_from..committed_len {
            dh = draft.forward_transformer(prefix[pos], pos, draft_req)?;
        }
        draft_hidden = dh;

        if stop || generated.len() >= config.max_tokens {
            break;
        }
    }

    // Invariant: both KV tables now contain exactly `prefix`, the committed
    // output (prompt + generated tokens), at positions 0..prefix.len().
    Ok((
        generated,
        SpeculativeStats {
            proposed: proposed_total,
            accepted: accepted_total,
            rounds,
            ema_acceptance: ema,
        },
    ))
}

#[test]
fn entropy_gate_adapts_gamma() {
    let cfg = SpeculativeConfig::default();
    assert_eq!(gamma_for_entropy(2, 0.1, &cfg), 3);
    assert_eq!(gamma_for_entropy(2, 3.0, &cfg), 1);
    assert_eq!(gamma_for_entropy(2, 1.0, &cfg), 2);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> SpeculativeConfig {
        SpeculativeConfig::default()
    }

    #[test]
    fn default_config() {
        let c = cfg();
        assert_eq!(c.gamma, 4);
        assert_eq!(c.min_gamma, 1);
        assert_eq!(c.max_gamma, 8);
        assert_eq!(c.initial_gamma, 4);
        assert!((c.acceptance_target - 0.6).abs() < 1e-6);
        assert!(c.use_batched_verify);
        assert_eq!(c.max_tokens, 64);
        assert_eq!(c.temperature, 0.0);
    }

    #[test]
    fn acceptance_stats_ratio() {
        assert!((acceptance_stats(3, 4) - 0.75).abs() < 1e-6);
        assert!((acceptance_stats(4, 4) - 1.0).abs() < 1e-6);
        assert!((acceptance_stats(0, 4) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn ngram_drafter_learns_and_proposes() {
        let mut d = NgramDrafter::new(2);
        // Teach it that [1,2] is followed by 3 and 4.
        d.observe(&[1, 2, 3]);
        d.observe(&[1, 2, 4]);
        assert_eq!(d.entries(), 1);
        let first = d.propose(&[9, 1, 2], 4);
        assert_eq!(first.len(), 4);
        assert!(first.iter().all(|&t| t == 3 || t == 4));
        // Round-robin advances to the next continuation.
        let second = d.propose(&[9, 1, 2], 4);
        assert_ne!(first, second);
        // Unseen context yields no proposal.
        assert!(d.propose(&[7, 8], 4).is_empty());
    }

    #[test]
    fn acceptance_stats_edges() {
        assert_eq!(acceptance_stats(0, 0), 0.0);
        assert_eq!(acceptance_stats(9, 4), 1.0);
    }

    #[test]
    fn acceptance_math_round_rate() {
        // A round always emits one extra token: the correction on rejection or
        // the bonus on a perfect match. Its round-level acceptance rate is
        // (accepted + 1) / (gamma + 1).
        let round_rate =
            |accepted: usize, gamma: usize| -> f32 { acceptance_stats(accepted + 1, gamma + 1) };
        assert!((round_rate(4, 4) - 1.0).abs() < 1e-6); // all matched + bonus
        assert!((round_rate(2, 4) - 0.6).abs() < 1e-6); // 2 accepted + correction
        assert!((round_rate(0, 4) - 0.2).abs() < 1e-6); // immediate rejection
        assert!((round_rate(0, 0) - 1.0).abs() < 1e-6); // bonus-only round

        // The emitted tail of a round is bounded by gamma + 1 tokens, and the
        // per-token acceptance ratio stays in [0, 1] for every gamma.
        for gamma in 0..8 {
            for accepted in 0..=gamma {
                assert!(accepted + 1 <= gamma + 1);
                let rate = acceptance_stats(accepted, gamma);
                assert!((0.0..=1.0).contains(&rate));
                if gamma > 0 {
                    assert!((rate - accepted as f32 / gamma as f32).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn adaptive_gamma_grows_shrinks_and_holds() {
        let mut c = cfg();
        c.acceptance_target = 0.6;
        let hi = c.max_gamma;
        let lo = c.min_gamma;

        // Above the target: grow by exactly one, capped at max_gamma.
        assert_eq!(update_gamma(4, 0.9, &c), 5);
        assert_eq!(update_gamma(4, 0.6, &c), 4); // exactly target: hold
        assert_eq!(update_gamma(4, 0.61, &c), 5);
        assert_eq!(update_gamma(hi, 1.0, &c), hi); // ceiling

        // Below half the target: shrink by one, floored at min_gamma.
        assert_eq!(update_gamma(4, 0.2, &c), 3); // 0.2 < 0.3
        assert_eq!(update_gamma(4, 0.31, &c), 4); // 0.31 >= 0.3: hold
        assert_eq!(update_gamma(lo, 0.0, &c), lo); // floor
    }

    #[test]
    fn adaptive_gamma_clamps_to_configured_range() {
        let mut c = cfg();
        c.min_gamma = 2;
        c.max_gamma = 6;
        assert_eq!(clamp_gamma(0, &c), 2);
        assert_eq!(clamp_gamma(99, &c), 6);
        assert_eq!(clamp_gamma(4, &c), 4);
        // Out-of-range incoming γ is clamped before the update is applied.
        assert_eq!(update_gamma(0, 1.0, &c), 3); // 2 -> grow
        assert_eq!(update_gamma(99, 0.0, &c), 5); // 6 -> shrink
    }

    #[test]
    fn ema_bounds_and_direction() {
        // EMA always stays in [0, 1] for arbitrary inputs.
        for ema in [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
            for rate in [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
                let out = update_ema(ema, rate);
                assert!((0.0..=1.0).contains(&out), "ema={ema} rate={rate} -> {out}");
            }
        }
        // Fixed point of the 0.8/0.2 weighting is the rate itself.
        assert!((update_ema(0.0, 1.0) - 0.2).abs() < 1e-6);
        assert!((update_ema(1.0, 0.0) - 0.8).abs() < 1e-6);
        assert!((update_ema(0.5, 0.5) - 0.5).abs() < 1e-6);
        // Repeated application converges toward a constant rate.
        let mut e = 0.0;
        for _ in 0..40 {
            e = update_ema(e, 0.9);
        }
        assert!((e - 0.9).abs() < 1e-3);
    }

    #[test]
    fn stats_helper_acceptance_math() {
        // Pure helper folds the cumulative ratio into the supplied EMA once.
        let s = stats(0.5, 3, 4, 2);
        assert_eq!(s.proposed, 4);
        assert_eq!(s.accepted, 3);
        assert_eq!(s.rounds, 2);
        let expected = update_ema(0.5, 0.75);
        assert!((s.ema_acceptance - expected).abs() < 1e-6);

        // Zero proposals contribute a zero rate, pulling the EMA down by 0.2.
        let s0 = stats(1.0, 0, 0, 0);
        assert_eq!(s0.proposed, 0);
        assert_eq!(s0.accepted, 0);
        assert_eq!(s0.rounds, 0);
        assert!((s0.ema_acceptance - 0.8).abs() < 1e-6);

        // accepted is clamped to proposed before the ratio is taken.
        let s1 = stats(0.0, 9, 4, 1);
        assert!((s1.ema_acceptance - 0.2).abs() < 1e-6);
    }
}
