//! Sliding-window attention with bounded KV replay.
//!
//! A sliding window keeps only the most recent `window` tokens visible. Once
//! decoding moves past the first window, the oldest tokens fall out of scope
//! and the KV state must be rebuilt by re-prefilling a fixed-size slice; this
//! module computes that slice and the resulting bounded KV memory budget.

use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingWindow {
    /// Number of tokens that remain visible to attention.
    pub window: usize,
    /// Number of visible tokens retained in the cache across a window slide.
    pub replay: usize,
}

impl Default for SlidingWindow {
    fn default() -> Self {
        Self {
            window: 4096,
            replay: 512,
        }
    }
}

/// Half-open range of token indices the model may attend to at `pos`:
/// `[max(0, pos + 1 - window), pos + 1)`.
pub fn visible_range(pos: usize, cfg: &SlidingWindow) -> Range<usize> {
    let end = pos.saturating_add(1);
    let start = end.saturating_sub(cfg.window);
    start..end
}

/// True once the token at `pos` pushes the required context past one full
/// window (i.e. the first token would be evicted).
pub fn need_replay(pos: usize, cfg: &SlidingWindow) -> bool {
    pos >= cfg.window
}

/// Tokens that must be re-prefilled to rebuild a bounded KV window.
///
/// Of the `window` visible tokens, the trailing `replay` tokens are kept from
/// the old KV state; the remaining (most recent) `window - replay` tokens are
/// re-prefilled. This returns that slice from `all_tokens`, clamped to the
/// tokens available at `pos` so it is safe to call before the first replay.
pub fn replay_tokens(all_tokens: &[u32], pos: usize, cfg: &SlidingWindow) -> Vec<u32> {
    let visible = visible_range(pos, cfg);
    let end = visible.end.min(all_tokens.len());
    let take = cfg.window.saturating_sub(cfg.replay);
    let start = end.saturating_sub(take);
    all_tokens[start..end].to_vec()
}

/// Upper bound on KV bytes for a bounded sliding window.
///
/// Both K and V are stored for every layer, key, and visible token:
/// `layers * kv_dim * 2 * window * bytes_per_value`.
pub fn bounded_kv_bytes(
    layers: usize,
    kv_dim: usize,
    cfg: &SlidingWindow,
    bytes_per_value: usize,
) -> u64 {
    (layers as u64)
        .saturating_mul(kv_dim as u64)
        .saturating_mul(2)
        .saturating_mul(cfg.window as u64)
        .saturating_mul(bytes_per_value as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_documented_window() {
        let cfg = SlidingWindow::default();
        assert_eq!(cfg.window, 4096);
        assert_eq!(cfg.replay, 512);
    }

    #[test]
    fn visible_range_boundaries() {
        let cfg = SlidingWindow {
            window: 8,
            replay: 2,
        };
        assert_eq!(visible_range(0, &cfg), 0..1);
        assert_eq!(visible_range(7, &cfg), 0..8); // exactly one full window
        assert_eq!(visible_range(8, &cfg), 1..9); // slides by one
        assert_eq!(visible_range(20, &cfg), 13..21);
        // Saturating math keeps the half-open range well-formed at the limit.
        let last = visible_range(usize::MAX, &cfg);
        assert_eq!(last.start, usize::MAX - 8);
        assert_eq!(last.end, usize::MAX);
    }

    #[test]
    fn replay_needed_only_past_window() {
        let cfg = SlidingWindow {
            window: 8,
            replay: 2,
        };
        assert!(!need_replay(0, &cfg));
        assert!(!need_replay(7, &cfg));
        assert!(need_replay(8, &cfg));
        assert!(need_replay(100, &cfg));
    }

    #[test]
    fn replay_token_count_is_window_minus_replay() {
        let cfg = SlidingWindow {
            window: 8,
            replay: 2,
        };
        let all: Vec<u32> = (0..20).collect();
        // Past the window, a full window-replay slice is re-prefilled.
        let got = replay_tokens(&all, 19, &cfg);
        assert_eq!(got.len(), cfg.window - cfg.replay);
        assert_eq!(got, vec![14, 15, 16, 17, 18, 19]);
        // Before the window there are fewer tokens than the replay slice; the
        // helper clamps instead of panicking.
        assert_eq!(replay_tokens(&all, 2, &cfg), vec![0, 1, 2]);
        assert!(replay_tokens(&[], 19, &cfg).is_empty());
    }

    #[test]
    fn bounded_kv_math() {
        let cfg = SlidingWindow {
            window: 4096,
            replay: 512,
        };
        // 4 layers * 64 kv_dim * (K+V) * 4096 tokens * 2 bytes = 4 MiB.
        assert_eq!(bounded_kv_bytes(4, 64, &cfg, 2), 4 * 1024 * 1024);
        // Replay does not grow the bound: it is part of the same window.
        let other = SlidingWindow {
            window: 4096,
            replay: 1,
        };
        assert_eq!(
            bounded_kv_bytes(4, 64, &cfg, 2),
            bounded_kv_bytes(4, 64, &other, 2)
        );
        assert_eq!(bounded_kv_bytes(0, 64, &cfg, 2), 0);
    }
}
