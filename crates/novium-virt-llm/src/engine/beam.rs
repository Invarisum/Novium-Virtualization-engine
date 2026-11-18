//! Beam search and parallel (Gumbel top-k) sampling helpers.
//!
//! These are pure decoding-quality primitives: they do not drive the engine
//! directly. The parent engine owns the KV requests (`Beam::kv_req_id`) and
//! decides how to fork/merge caches for each surviving beam.

use rand::Rng;
use std::cmp::Ordering;

/// One hypothesis in a beam search.
#[derive(Debug, Clone)]
pub struct Beam {
    /// Full token sequence for this hypothesis (prompt included by convention).
    pub tokens: Vec<u32>,
    /// Cumulative log-probability of the sequence.
    pub score: f32,
    /// KV-cache request this beam's state lives in.
    pub kv_req_id: u64,
}

impl Beam {
    /// Start a beam from a token prefix with zero cumulative log-probability.
    pub fn new(tokens: Vec<u32>, kv_req_id: u64) -> Self {
        Self {
            tokens,
            score: 0.0,
            kv_req_id,
        }
    }

    /// Append a continuation token and fold in its log-probability.
    pub fn extend(&mut self, token: u32, log_prob: f32) {
        self.tokens.push(token);
        self.score += log_prob;
    }

    /// True once the beam emitted the end-of-sequence token.
    pub fn is_finished(&self, eos: u32) -> bool {
        self.tokens.last() == Some(&eos)
    }
}

/// Stateful beam-search holder. `step` and `finish` are free functions so the
/// engine can drive stateless passes over its own beam vectors; this struct is
/// a convenience container that keeps the configured width alongside them.
#[derive(Debug, Clone)]
pub struct BeamSearch {
    pub width: usize,
    pub beams: Vec<Beam>,
}

impl BeamSearch {
    pub fn new(width: usize) -> Self {
        Self {
            width: width.max(1),
            beams: Vec::new(),
        }
    }

    /// Top-`width` continuations of the currently held beams.
    pub fn step(&self, scores: &[Vec<f32>]) -> Vec<(usize, usize, f32)> {
        step(scores, &self.beams, self.width)
    }

    /// Finished beams only (when any exist), best-first, capped at `width`.
    pub fn finish(&self, eos: u32) -> Vec<Beam> {
        let mut out = finish(&self.beams, eos);
        out.truncate(self.width);
        out
    }
}

/// Deterministic beam ordering: higher score first, then shorter/lexicographically
/// smaller token sequences, then the owning KV request id as a final tie-break.
fn beam_order(a: &Beam, b: &Beam) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.tokens.cmp(&b.tokens))
        .then_with(|| a.kv_req_id.cmp(&b.kv_req_id))
}

/// Select the top-`width` continuations from per-beam token log-probabilities.
///
/// `scores[i][t]` is the log-probability of token `t` extending `beams[i]`.
/// The returned tuple is `(beam_index, token_id, cumulative_score)`.
/// Ties are broken deterministically by `(score desc, beam index asc,
/// token id asc)`.
pub fn step(scores: &[Vec<f32>], beams: &[Beam], width: usize) -> Vec<(usize, usize, f32)> {
    let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
    for (beam_index, row) in scores.iter().enumerate().take(beams.len()) {
        let base = beams[beam_index].score;
        for (token_id, &log_prob) in row.iter().enumerate() {
            // A NaN score has no meaningful ordering; drop it instead of
            // letting total_cmp float it to the front.
            if log_prob.is_nan() || base.is_nan() {
                continue;
            }
            candidates.push((beam_index, token_id, base + log_prob));
        }
    }
    candidates.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    candidates.truncate(width);
    candidates
}

/// Finalize a beam set: if at least one beam ended in `eos`, unfinished beams
/// are discarded. The survivors are returned best-first; when no beam finished,
/// the whole set is returned sorted. Use [`BeamSearch::finish`] to cap the
/// result at a configured width.
pub fn finish(beams: &[Beam], eos: u32) -> Vec<Beam> {
    let finished: Vec<Beam> = beams
        .iter()
        .filter(|b| b.is_finished(eos))
        .cloned()
        .collect();
    let mut out = if finished.is_empty() {
        beams.to_vec()
    } else {
        finished
    };
    out.sort_by(beam_order);
    out
}

/// Independent categorical draws without replacement using Gumbel top-k.
///
/// Adding a standard Gumbel sample to each logit and keeping the `n` largest
/// keys is equivalent to sampling `n` distinct categories proportional to
/// `exp(logits)`. One RNG draw per token makes the result reproducible for a
/// seeded RNG. Results are always distinct token ids; `n` is clamped to the
/// vocabulary size.
pub struct ParallelSampler {
    pub n: usize,
}

impl ParallelSampler {
    pub fn new(n: usize) -> Self {
        Self { n }
    }

    pub fn sample(&self, logits: &[f32], rng: &mut impl Rng) -> Vec<u32> {
        sample(logits, self.n, rng)
    }
}

pub fn sample(logits: &[f32], n: usize, rng: &mut impl Rng) -> Vec<u32> {
    if n == 0 || logits.is_empty() {
        return Vec::new();
    }
    let take = n.min(logits.len());
    let mut keyed: Vec<(f32, u32)> = Vec::with_capacity(logits.len());
    for (token_id, &logit) in logits.iter().enumerate() {
        // Clamp away 0 and 1 so -ln(-ln(u)) stays finite even at RNG extremes.
        let u: f32 = rng.gen_range(1e-7..=1.0 - 1e-7);
        let gumbel = -(-u.ln()).ln();
        keyed.push((logit + gumbel, token_id as u32));
    }
    keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    keyed.into_iter().take(take).map(|(_, id)| id).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn b(tokens: &[u32], score: f32) -> Beam {
        Beam {
            tokens: tokens.to_vec(),
            score,
            kv_req_id: 1,
        }
    }

    #[test]
    fn step_selects_top_width_by_cumulative_log_prob() {
        let beams = [b(&[1], 0.0), b(&[2], 0.0)];
        let scores = vec![vec![0.1, 0.3, 0.2], vec![0.4, 0.05, 0.0]];
        let got = step(&scores, &beams, 3);
        assert_eq!(
            got,
            vec![(1, 0, 0.4), (0, 1, 0.3), (0, 2, 0.2)],
            "top-3 continuations must be ordered by score desc"
        );

        // A beam's own score is added to each continuation.
        let scored_beams = [b(&[1], 1.0), b(&[2], 0.0)];
        let got = step(&[vec![0.1], vec![0.9]], &scored_beams, 2);
        assert_eq!(got[0], (0, 0, 1.1));
        assert_eq!(got[1], (1, 0, 0.9));
    }

    #[test]
    fn step_tie_break_is_beam_then_token() {
        let beams = [b(&[1], 0.0), b(&[2], 0.0)];
        let got = step(&[vec![0.2, 0.2], vec![0.2]], &beams, 3);
        assert_eq!(
            got,
            vec![(0, 0, 0.2), (0, 1, 0.2), (1, 0, 0.2)],
            "equal scores break by beam index, then token id"
        );
    }

    #[test]
    fn finish_drops_unfinished_when_a_beam_ended() {
        let eos = 9;
        let beams = [b(&[1, 2, 3], 5.0), b(&[4, 9], 1.0), b(&[6, 9], 2.0)];
        let got = finish(&beams, eos);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].tokens, vec![6, 9]);
        assert_eq!(got[1].tokens, vec![4, 9]);
    }

    #[test]
    fn finish_keeps_sorted_set_when_nothing_finished() {
        let beams = [b(&[1], 0.5), b(&[2], 2.0), b(&[3], 1.0)];
        let got = finish(&beams, 99);
        assert_eq!(
            got.iter().map(|x| x.score).collect::<Vec<_>>(),
            vec![2.0, 1.0, 0.5]
        );
    }

    #[test]
    fn parallel_sampler_is_distinct_and_deterministic() {
        let logits = vec![5.0, 4.0, 3.0, 2.0, 1.0, 0.0];
        let mut rng = StdRng::seed_from_u64(7);
        let a = sample(&logits, 4, &mut rng);
        let mut rng = StdRng::seed_from_u64(7);
        let b = sample(&logits, 4, &mut rng);
        assert_eq!(a, b, "seeded RNG must give reproducible samples");
        assert_eq!(a.len(), 4);
        let mut unique = a.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), a.len(), "samples must be distinct token ids");

        let sampler = ParallelSampler::new(3);
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(sampler.sample(&logits, &mut rng).len(), 3);
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(sample(&logits, 100, &mut rng).len(), logits.len());
        assert!(sample(&logits, 0, &mut rng).is_empty());
    }
}
