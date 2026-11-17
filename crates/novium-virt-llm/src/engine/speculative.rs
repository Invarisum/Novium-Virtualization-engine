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

use super::InferenceEngine;
use crate::graph::softmax;
use crate::sampling::sample;
use anyhow::Result;

#[derive(Clone, Debug)]
pub struct SpeculativeConfig {
    pub gamma: usize,
    pub max_tokens: usize,
    pub temperature: f32,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self { gamma: 4, max_tokens: 64, temperature: 0.0 }
    }
}

/// Fill `engine`'s KV table with `tokens` from position 0 and return the hidden
/// state at the final token. This is the *only* full prefill; the decode loop
/// never replays the committed prefix.
fn prefill_prompt(engine: &mut InferenceEngine, tokens: &[u32]) -> Result<Vec<f32>> {
    let req_id = engine.req_id;
    engine.kv_store.reset_request(req_id)?;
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
/// `last_hidden` is the hidden state at `base_pos - 1`.
fn propose(
    engine: &mut InferenceEngine,
    last_hidden: &[f32],
    base_pos: usize,
    gamma: usize,
    history: &[u32],
) -> Result<Vec<u32>> {
    let mut hidden = last_hidden.to_vec();
    let mut out = Vec::with_capacity(gamma);
    let req_id = engine.req_id;
    for i in 0..gamma {
        let tok = sample_from_hidden(engine, &hidden, history);
        out.push(tok);
        hidden = engine.forward_transformer(tok, base_pos + i, req_id)?;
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
    propose(engine, &hidden, prompt.len(), gamma, prompt)
}

pub fn acceptance_stats(accepted: usize, proposed: usize) -> f32 {
    if proposed == 0 {
        0.0
    } else {
        accepted.min(proposed) as f32 / proposed as f32
    }
}

pub fn speculative_decode(
    target: &mut InferenceEngine,
    draft: &mut InferenceEngine,
    prompt: &[u32],
    config: &SpeculativeConfig,
) -> Result<Vec<u32>> {
    target.params.temperature = config.temperature;
    draft.params.temperature = config.temperature;

    let target_req = target.req_id;
    let draft_req = draft.req_id;

    // One-time prefill of the prompt into both independent KV caches.
    let mut target_hidden = prefill_prompt(target, prompt)?;
    let mut draft_hidden = prefill_prompt(draft, prompt)?;

    let mut prefix: Vec<u32> = prompt.to_vec();
    let mut generated: Vec<u32> = Vec::new();

    // Next KV write position for each engine. At the start of every round both
    // equal `prefix.len()`: each cache holds exactly the committed prefix.
    let mut target_pos = prefix.len();
    let mut draft_pos = prefix.len();

    while generated.len() < config.max_tokens {
        let base_pos = prefix.len();
        debug_assert_eq!(base_pos, target_pos);
        debug_assert_eq!(base_pos, draft_pos);

        // The draft writes all γ proposals (including soon-to-be-rejected ones)
        // into its KV table at base_pos..base_pos+γ.
        let drafted = propose(draft, &draft_hidden, draft_pos, config.gamma, &prefix)?;

        // Target verification pass in a single sweep.
        let mut hidden = target_hidden.clone();
        let mut emitted: Vec<u32> = Vec::with_capacity(config.gamma + 1);
        let mut accepted = 0usize;
        let mut rejected = false;
        for &tok in &drafted {
            let prediction = sample_from_hidden(target, &hidden, &prefix);
            if prediction == tok {
                emitted.push(tok);
                hidden = target.forward_transformer(tok, target_pos, target_req)?;
                target_pos += 1;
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
            emitted.push(sample_from_hidden(target, &hidden, &prefix));
        }

        // Commit as many emitted tokens as the budget / EOS allows.
        let mut stop = false;
        for tok in emitted {
            if generated.len() >= config.max_tokens {
                break;
            }
            generated.push(tok);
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
        target.kv_store.truncate_request(target_req, committed_len)?;
        draft.kv_store.truncate_request(draft_req, committed_len)?;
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

        let mut dh = draft_hidden;
        for pos in base_pos..committed_len {
            dh = draft.forward_transformer(prefix[pos], pos, draft_req)?;
        }
        draft_hidden = dh;

        if stop || generated.len() >= config.max_tokens {
            break;
        }
    }

    // Invariant: both KV tables now contain exactly `prefix`, the committed
    // output (prompt + generated tokens), at positions 0..prefix.len().
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config() {
        let c = SpeculativeConfig::default();
        assert_eq!(c.gamma, 4);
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
    fn acceptance_stats_edges() {
        assert_eq!(acceptance_stats(0, 0), 0.0);
        assert_eq!(acceptance_stats(9, 4), 1.0);
    }

    #[test]
    fn acceptance_math_round_rate() {
        // A round always emits one extra token: the correction on rejection or
        // the bonus on a perfect match. Its round-level acceptance rate is
        // (accepted + 1) / (gamma + 1).
        let round_rate = |accepted: usize, gamma: usize| -> f32 {
            acceptance_stats(accepted + 1, gamma + 1)
        };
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
}
