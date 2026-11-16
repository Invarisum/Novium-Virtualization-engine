//! Speculative decoding: a small draft model proposes γ tokens and the target
//! model verifies them in a single pass.
//!
//! KV consistency: the draft writes proposed (possibly rejected) tokens into
//! its cache and the target writes accepted ones into its own. Before every
//! round we reset both request KV tables with `kv_store.free_request` and
//! rebuild them by replaying only the committed prefix via `forward_transformer`.
//! This guarantees a rejected token never leaves stale KV behind.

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

/// Free the request's KV table and rebuild it from `prefix`, returning the
/// hidden state at the final prefix position.
fn replay_prefix(engine: &mut InferenceEngine, prefix: &[u32]) -> Result<Vec<f32>> {
    let req_id = engine.req_id;
    engine.kv_store.free_request(req_id)?;
    let mut hidden = vec![0.0f32; engine.model.config().embedding_dim];
    for (pos, &tok) in prefix.iter().enumerate() {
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

/// Convenience draft helper: prefill `engine` with `prompt` and propose `gamma`
/// continuation tokens.
pub fn draft_tokens(
    engine: &mut InferenceEngine,
    prompt: &[u32],
    gamma: usize,
) -> Result<Vec<u32>> {
    let hidden = replay_prefix(engine, prompt)?;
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

    let mut prefix: Vec<u32> = prompt.to_vec();
    let mut target_hidden = replay_prefix(target, prompt)?;
    let mut draft_hidden = replay_prefix(draft, prompt)?;
    let mut generated: Vec<u32> = Vec::new();

    while generated.len() < config.max_tokens {
        let base_pos = prefix.len();
        let drafted = propose(draft, &draft_hidden, base_pos, config.gamma, &prefix)?;

        let mut hidden = target_hidden.clone();
        let mut emitted: Vec<u32> = Vec::with_capacity(config.gamma + 1);
        let mut rejected = false;

        for (i, &tok) in drafted.iter().enumerate() {
            let prediction = sample_from_hidden(target, &hidden, &prefix);
            if prediction == tok {
                emitted.push(tok);
                let req_id = target.req_id;
                hidden = target.forward_transformer(tok, base_pos + i, req_id)?;
            } else {
                emitted.push(prediction);
                rejected = true;
                break;
            }
        }

        if !rejected {
            emitted.push(sample_from_hidden(target, &hidden, &prefix));
        }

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
        if stop || generated.len() >= config.max_tokens {
            break;
        }

        target_hidden = replay_prefix(target, &prefix)?;
        draft_hidden = replay_prefix(draft, &prefix)?;
    }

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
}
