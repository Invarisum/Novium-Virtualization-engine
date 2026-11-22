//! Attention-guided KV compaction: keep ~2–5% of tokens, repack their K/V,
//! and reclaim the rest. This is what makes a 2M-token *logical* context fit in
//! a bounded (e.g. 3 GB) KV budget.
//!
//! # Model
//!
//! Physical KV slots are decoupled from logical token positions:
//! `physical = logical - removed`. Every retained token is stored at a
//! contiguous physical slot. RoPE is baked into K at write time using the
//! *logical* position, so repacking preserves relative attention exactly.
//!
//! # Filter
//!
//! Each decode step accumulates per-token softmax attention mass (averaged
//! across heads) from `paged_attention_decode_with_scores`. On compaction we
//! keep: the first `keep_first` slots (system prompt / BOS), the last
//! `keep_recent` slots (recency), and the highest-scoring remaining slots up
//! to `budget_tokens`. Scores decay every cycle so stale popularity fades.

use anyhow::{anyhow, Result};
use novium_virt_kvcache::PagedKvStore;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CompactConfig {
    /// Target number of KV tokens to retain after compaction. 0 disables.
    pub budget_tokens: usize,
    /// Always retain this many leading tokens (system prompt / BOS).
    pub keep_first: usize,
    /// Always retain this many trailing tokens (recent context).
    pub keep_recent: usize,
    /// Multiply accumulated scores by this factor each compaction.
    pub score_decay: f32,
    /// Auto-compact when physical KV exceeds `budget_tokens * trigger_ratio`.
    pub trigger_ratio: f32,
}

impl Default for CompactConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 0,
            keep_first: 64,
            keep_recent: 512,
            score_decay: 0.5,
            trigger_ratio: 1.5,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactStats {
    pub before: usize,
    pub after: usize,
    pub removed: usize,
}

/// Maximum retained tokens that fit in `kv_bytes` at a given codec.
/// `bytes_per_value` is ~1.0625 for Q8_0 (34 bytes / 32 values) and ~0.5
/// for 4-bit. K and V are both stored.
pub fn budget_for_kv_bytes(
    kv_bytes: u64,
    layers: usize,
    kv_dim: usize,
    bytes_per_value: f32,
) -> usize {
    let per_token = (layers as f64) * (kv_dim as f64) * 2.0 * (bytes_per_value as f64);
    if per_token <= 0.0 {
        return 0;
    }
    ((kv_bytes as f64) / per_token) as usize
}

#[derive(Debug, Default)]
pub struct KvCompactor {
    cfg: CompactConfig,
    /// Logical tokens dropped before the current position, per request.
    removed: HashMap<u64, usize>,
    /// Accumulated attention mass per physical KV slot, per request.
    scores: HashMap<u64, Vec<f32>>,
    /// Exact number of physical KV slots written, per request.
    phys_len: HashMap<u64, usize>,
}

impl KvCompactor {
    pub fn new(cfg: CompactConfig) -> Self {
        Self {
            cfg,
            removed: HashMap::new(),
            scores: HashMap::new(),
            phys_len: HashMap::new(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.budget_tokens > 0
    }
    pub fn config(&self) -> &CompactConfig {
        &self.cfg
    }

    pub fn set_config(&mut self, cfg: CompactConfig) {
        self.cfg = cfg;
    }

    /// Clear compaction state for one request.
    pub fn reset_request(&mut self, req: u64) {
        self.removed.remove(&req);
        self.scores.remove(&req);
        self.phys_len.remove(&req);
    }

    /// Clear all compaction state (new session).
    pub fn reset(&mut self) {
        self.removed.clear();
        self.scores.clear();
        self.phys_len.clear();
    }

    /// Note that physical slots `0..phys_end` are now occupied.
    pub fn note(&mut self, req: u64, phys_end: usize) {
        // Exact, not max: after compaction the physical length shrinks and a
        // stale maximum would keep re-triggering compaction forever.
        self.phys_len.insert(req, phys_end);
    }

    /// Physical KV slot for a logical token position.
    pub fn physical_pos(&self, req: u64, logical: usize) -> usize {
        logical.saturating_sub(self.removed.get(&req).copied().unwrap_or(0))
    }

    /// Record attention mass for gathered physical slots `[start, start+len)`.
    /// `mass[i]` is the mean softmax mass for physical slot `start + i`.
    pub fn record(&mut self, req: u64, start: usize, mass: &[f32]) {
        if mass.is_empty() {
            return;
        }
        let entry = self.scores.entry(req).or_default();
        let need = start + mass.len();
        if entry.len() < need {
            entry.resize(need, 0.0);
        }
        for (i, &m) in mass.iter().enumerate() {
            entry[start + i] += m;
        }
    }

    /// Physical KV length seen so far for this request.
    pub fn physical_len(&self, req: u64) -> usize {
        self.phys_len.get(&req).copied().unwrap_or(0)
    }

    /// Whether auto-compaction should run now.
    pub fn should_compact(&self, req: u64) -> bool {
        if !self.enabled() {
            return false;
        }
        let len = self.physical_len(req);
        let trigger = (self.cfg.budget_tokens as f32 * self.cfg.trigger_ratio) as usize;
        len > trigger && len > self.cfg.budget_tokens
    }

    /// Select which physical slots to retain.
    fn select(&self, req: u64, n: usize) -> Vec<usize> {
        let budget = self.cfg.budget_tokens.min(n);
        let mut keep = vec![false; n];
        // Pin sets must fit inside the budget, otherwise compaction cannot
        // actually shrink the cache (first + recent alone == n).
        let first = self.cfg.keep_first.min(n).min(budget);
        for i in 0..first {
            keep[i] = true;
        }
        let recent = self
            .cfg
            .keep_recent
            .min(n)
            .min(budget.saturating_sub(first));
        for i in n.saturating_sub(recent)..n {
            keep[i] = true;
        }
        let mut count = keep.iter().filter(|&&k| k).count();
        if count < budget {
            let scores = self.scores.get(&req);
            let mut ranked: Vec<(usize, f32)> = (0..n)
                .filter(|&i| !keep[i])
                .map(|i| (i, scores.and_then(|s| s.get(i)).copied().unwrap_or(0.0)))
                .collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (i, _) in ranked {
                if count >= budget {
                    break;
                }
                keep[i] = true;
                count += 1;
            }
        }
        keep.iter()
            .enumerate()
            .filter_map(|(i, &k)| k.then_some(i))
            .collect()
    }

    /// Compact a request's KV in place. Returns `None` if nothing to do.
    pub fn compact(
        &mut self,
        store: &mut PagedKvStore,
        req: u64,
        kv_dim: usize,
    ) -> Result<Option<CompactStats>> {
        if !self.enabled() {
            return Ok(None);
        }
        // Use the max physical length across layers so we do not truncate a
        // layer that has one more token written than another.
        let layers: Vec<usize> = {
            let mut l: Vec<usize> = store
                .tables
                .keys()
                .filter(|(r, _)| *r == req)
                .map(|(_, l)| *l)
                .collect();
            l.sort_unstable();
            l
        };
        if layers.is_empty() {
            return Ok(None);
        }
        let n = self.physical_len(req);
        if n <= self.cfg.budget_tokens {
            return Ok(None);
        }
        let selected = self.select(req, n);
        let after = selected.len();
        if after >= n {
            return Ok(None);
        }

        // Read every retained token before any write — writes repack to 0..after
        // and would otherwise clobber unread sources.
        let mut payload: Vec<Vec<(Vec<f32>, Vec<f32>)>> = Vec::with_capacity(layers.len());
        for &layer in &layers {
            let mut rows = Vec::with_capacity(after);
            for &src in &selected {
                let kv = store
                    .get_kv_f32(req, layer, src, kv_dim)
                    .ok_or_else(|| anyhow!("KV missing at layer {layer} slot {src}"))?;
                rows.push((kv.0, kv.1));
            }
            payload.push(rows);
        }

        // Repack to contiguous slots 0..after.
        for (li, &layer) in layers.iter().enumerate() {
            for (dst, (k, v)) in payload[li].iter().enumerate() {
                store.put_kv_f32(req, layer, dst, k, v)?;
            }
        }
        let removed = n - after;
        store.truncate_request(req, after)?;

        // Reindex scores to the new physical slots and apply decay.
        let old_scores = self.scores.get(&req).cloned().unwrap_or_default();
        let decay = self.cfg.score_decay.clamp(0.0, 1.0);
        let new_scores: Vec<f32> = selected
            .iter()
            .map(|&i| old_scores.get(i).copied().unwrap_or(0.0) * decay)
            .collect();
        self.scores.insert(req, new_scores);
        self.phys_len.insert(req, after);
        *self.removed.entry(req).or_insert(0) += removed;

        Ok(Some(CompactStats {
            before: n,
            after,
            removed,
        }))
    }

    /// Stats for observability.
    pub fn stats(&self, req: u64) -> (usize, usize) {
        (
            self.physical_len(req),
            self.removed.get(&req).copied().unwrap_or(0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_math_for_three_gb() {
        // Qwen3-0.6B: 28 layers, kv_dim = 8 * 128 = 1024.
        let n = budget_for_kv_bytes(3u64 << 30, 28, 1024, 1.0625);
        assert!((50_000..=55_000).contains(&n), "Q8_0 budget = {n}");
        let n4 = budget_for_kv_bytes(3u64 << 30, 28, 1024, 0.5);
        assert!((105_000..=120_000).contains(&n4), "Q4 budget = {n4}");
    }

    #[test]
    fn physical_pos_tracks_removed() {
        let mut c = KvCompactor::new(CompactConfig::default());
        assert_eq!(c.physical_pos(1, 100), 100);
        c.removed.insert(1, 30);
        assert_eq!(c.physical_pos(1, 100), 70);
        assert_eq!(c.physical_pos(2, 100), 100);
    }

    #[test]
    fn select_keeps_first_recent_and_hot() {
        let c = KvCompactor::new(CompactConfig {
            budget_tokens: 3,
            keep_first: 1,
            keep_recent: 1,
            score_decay: 0.5,
            trigger_ratio: 1.5,
        });
        // 8 slots: slot 3 has the highest middle score.
        let mut scores = vec![0.0; 8];
        scores[3] = 1.0;
        let mut comp = c;
        comp.scores.insert(1, scores);
        let sel = comp.select(1, 8);
        assert_eq!(sel, vec![0, 3, 7]);
    }

    #[test]
    fn compact_repacks_and_updates_offset() {
        let dim = 8;
        // Realistic geometry: 8 tokens per block (block_size = dim*8*8).
        let mut store = PagedKvStore::new(64, dim * 8 * 8);
        store.allocate_blocks(1, 0, 5).unwrap();
        // Write 40 logical tokens; compaction keeps first 2 + last 2 = 4.
        for t in 0..40 {
            store
                .put_kv_f32(1, 0, t, &vec![t as f32; dim], &vec![t as f32; dim])
                .unwrap();
        }
        let mut comp = KvCompactor::new(CompactConfig {
            budget_tokens: 4,
            keep_first: 2,
            keep_recent: 2,
            score_decay: 0.5,
            trigger_ratio: 1.5,
        });
        comp.note(1, 40);
        comp.scores.insert(1, vec![0.0; 40]);
        let st = comp.compact(&mut store, 1, dim).unwrap().unwrap();
        assert_eq!(st.before, 40);
        assert_eq!(st.after, 4);
        assert_eq!(comp.physical_pos(1, 40), 4);
        let (k, _) = store.get_kv_f32(1, 0, 0, dim).unwrap();
        assert_eq!(k, vec![0.0; dim]);
        let (k, _) = store.get_kv_f32(1, 0, 3, dim).unwrap();
        assert_eq!(k, vec![39.0; dim]);
    }
}
