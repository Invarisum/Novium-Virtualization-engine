//! Continuous batching scheduler: chunked prefill, iteration-level decode,
//! streaming responses and prefix-cache aware request admission.
//!
//! Scheduler policies: priority/arrival ordered admission, a KV
//! token budget with preemption, per-tick prefill budgeting, deadlines and
//! request cancellation.

use crate::engine::{DecodeItem, InferenceEngine, KV_TOKENS_PER_BLOCK};
use crate::sampling::SamplingParams;
use anyhow::Result;
use novium_virt_kvcache::PagedKvStore;
use novium_virt_serve::{StreamEvent, TextGenerator};
use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Scheduling priority. Higher variants are admitted before lower ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Low,
    Normal,
    High,
    Critical,
}

/// Per-request scheduling options for [`BatchEngine::submit_with_options`].
#[derive(Debug, Clone)]
pub struct RequestOptions {
    pub priority: Priority,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub deadline_ms: Option<u64>,
}

impl Default for RequestOptions {
    fn default() -> Self {
        Self {
            priority: Priority::Normal,
            max_tokens: 256,
            stop: Vec::new(),
            deadline_ms: None,
        }
    }
}

/// Counters and live gauges returned by [`BatchEngine::stats`].
#[derive(Debug, Clone, Copy)]
pub struct SchedulerStats {
    pub requests: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub batches: u64,
    pub cache_hits: u64,
    /// Requests evicted back to the waiting queue by the KV budget.
    pub preemptions: u64,
    /// Useful (decode) tokens per second since engine creation.
    pub goodput_tokens_per_s: f64,
    /// Requests currently prefilling/decoding.
    pub running: u64,
    /// Requests queued for admission.
    pub waiting: u64,
    started: Instant,
}

impl Default for SchedulerStats {
    fn default() -> Self {
        Self {
            requests: 0,
            prefill_tokens: 0,
            decode_tokens: 0,
            batches: 0,
            cache_hits: 0,
            preemptions: 0,
            goodput_tokens_per_s: 0.0,
            running: 0,
            waiting: 0,
            started: Instant::now(),
        }
    }
}

/// Backwards-compatible alias (the crate root re-exports this as `BatchStats`).
pub type Stats = SchedulerStats;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill { next: usize },
    Decode { pos: usize },
    Done,
}

struct Request {
    id: u64,
    /// Original prompt tokens (stable prefix-cache key).
    tokens: Vec<u32>,
    /// Full sequence resident in the KV cache: prompt + generated tokens.
    input: Vec<u32>,
    params: SamplingParams,
    max_tokens: usize,
    pos: usize,
    generated: Vec<u32>,
    last: u32,
    hidden: Vec<f32>,
    phase: Phase,
    tx: mpsc::UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    stop: Vec<String>,
    text: String,
    priority: Priority,
    arrival: u64,
    deadline: Option<Instant>,
    /// Re-admitted after preemption: replay the full history, keep tokens.
    resumed: bool,
    cancelled: bool,
}

impl Request {
    fn observe(&mut self, text: &str) -> bool {
        self.text.push_str(text);
        self.stop
            .iter()
            .any(|s| !s.is_empty() && self.text.contains(s))
    }

    /// KV tokens occupied now (or required on admission).
    fn kv_tokens(&self) -> u64 {
        self.input.len() as u64
    }
}

pub struct BatchConfig {
    pub max_batch: usize,
    pub chunk_size: usize,
    pub max_wait_ms: u64,
    /// Total KV-token budget shared by all running requests.
    pub max_total_tokens: usize,
    /// Maximum prompt tokens prefilled across all requests in one tick.
    pub max_prefill_tokens: usize,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            max_batch: 32,
            chunk_size: 512,
            max_wait_ms: 4,
            max_total_tokens: 1 << 20,
            max_prefill_tokens: 8192,
        }
    }
}

pub struct BatchEngine {
    inner: Mutex<Inner>,
    next_id: AtomicU64,
    pub config: BatchConfig,
    pub model_name: String,
}

struct Inner {
    engine: InferenceEngine,
    waiting: VecDeque<Request>,
    running: HashMap<u64, Request>,
    stats: SchedulerStats,
}

// --- Pure policy helpers (also unit-tested) ---------------------------------

/// Waiting order: highest priority first, then earliest arrival (FIFO).
fn admission_cmp(a: (Priority, u64), b: (Priority, u64)) -> Ordering {
    b.0.cmp(&a.0).then(a.1.cmp(&b.1))
}

/// Preemption victim order: lowest priority first, then newest arrival.
fn victim_cmp(a: (Priority, u64), b: (Priority, u64)) -> Ordering {
    a.0.cmp(&b.0).then(b.1.cmp(&a.1))
}

fn can_admit(used: u64, need: u64, cap: u64) -> bool {
    used.saturating_add(need) <= cap
}

fn sort_waiting(waiting: &mut VecDeque<Request>) {
    let mut items: Vec<Request> = std::mem::take(waiting).into_iter().collect();
    items.sort_by(|a, b| admission_cmp((a.priority, a.arrival), (b.priority, b.arrival)));
    *waiting = items.into_iter().collect();
}

#[derive(Debug, PartialEq, Eq)]
enum CancelLocation {
    Waiting,
    Running,
    Missing,
}

fn cancel_location(id: u64, waiting: &[u64], running: &[u64]) -> CancelLocation {
    if waiting.contains(&id) {
        CancelLocation::Waiting
    } else if running.contains(&id) {
        CancelLocation::Running
    } else {
        CancelLocation::Missing
    }
}

/// Prepare a request for the running set. Preempted requests keep their
/// generated tokens and replay the full history to rebuild freed KV blocks.
fn admit(
    req: &mut Request,
    engine: &mut InferenceEngine,
    stats: &mut SchedulerStats,
) -> Result<()> {
    if req.resumed {
        req.resumed = false;
        req.phase = Phase::Prefill { next: 0 };
        req.pos = 0;
        tracing::info!(
            req_id = req.id,
            tokens = req.input.len(),
            "re-admitting preempted request"
        );
        return Ok(());
    }
    req.prompt_tokens = req.tokens.len();
    let layers = engine.model.config().num_layers;
    let hash = PagedKvStore::hash_tokens(&req.input);
    let mut reused = 0usize;
    for layer in 0..layers {
        if let Some(blocks) = engine.kv_store.lookup_prefix(hash, layer) {
            reused = (blocks.len() * KV_TOKENS_PER_BLOCK).min(req.input.len());
            engine.kv_store.adopt_prefix(req.id, layer, blocks)?;
        }
    }
    if reused > 0 {
        stats.cache_hits += 1;
        req.phase = Phase::Prefill {
            next: reused.saturating_sub(1),
        };
        req.pos = reused.saturating_sub(1);
    }
    Ok(())
}

impl BatchEngine {
    pub fn new(engine: InferenceEngine, config: BatchConfig) -> Self {
        let model_name = engine.model.config().name.clone();
        Self {
            inner: Mutex::new(Inner {
                engine,
                waiting: VecDeque::new(),
                running: HashMap::new(),
                stats: SchedulerStats::default(),
            }),
            next_id: AtomicU64::new(1),
            config,
            model_name,
        }
    }

    pub fn submit(
        &self,
        tokens: Vec<u32>,
        params: SamplingParams,
        max_tokens: usize,
    ) -> (u64, mpsc::UnboundedReceiver<StreamEvent>) {
        self.submit_with_stop(tokens, params, max_tokens, Vec::new())
    }

    pub fn submit_with_stop(
        &self,
        tokens: Vec<u32>,
        params: SamplingParams,
        max_tokens: usize,
        stop: Vec<String>,
    ) -> (u64, mpsc::UnboundedReceiver<StreamEvent>) {
        self.submit_with_options(
            tokens,
            params,
            RequestOptions {
                max_tokens,
                stop,
                ..RequestOptions::default()
            },
        )
    }

    /// Submit with priority, max tokens, stop strings and an optional deadline.
    pub fn submit_with_options(
        &self,
        tokens: Vec<u32>,
        params: SamplingParams,
        options: RequestOptions,
    ) -> (u64, mpsc::UnboundedReceiver<StreamEvent>) {
        let id = self.next_id.fetch_add(1, AtomicOrdering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let deadline = options
            .deadline_ms
            .map(|ms| Instant::now() + Duration::from_millis(ms));
        let input = tokens.clone();
        let req = Request {
            id,
            tokens,
            input,
            params,
            max_tokens: options.max_tokens,
            pos: 0,
            generated: Vec::new(),
            last: 0,
            hidden: Vec::new(),
            phase: Phase::Prefill { next: 0 },
            tx,
            prompt_tokens: 0,
            stop: options.stop,
            text: String::new(),
            priority: options.priority,
            arrival: id, // ids are monotonic, so they double as arrival order
            deadline,
            resumed: false,
            cancelled: false,
        };
        let mut inner = self.inner.lock().unwrap();
        inner.waiting.push_back(req);
        inner.stats.requests += 1;
        (id, rx)
    }

    /// Remove a queued request, or flag a running one to finish at this tick.
    pub fn cancel(&self, id: u64) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let waiting: Vec<u64> = inner.waiting.iter().map(|r| r.id).collect();
        let running: Vec<u64> = inner.running.keys().copied().collect();
        match cancel_location(id, &waiting, &running) {
            CancelLocation::Waiting => {
                inner.waiting.retain(|r| r.id != id);
                tracing::info!(req_id = id, "cancelled queued request");
                true
            }
            CancelLocation::Running => {
                if let Some(req) = inner.running.get_mut(&id) {
                    req.phase = Phase::Done;
                    req.cancelled = true;
                    tracing::info!(req_id = id, "cancelled running request");
                }
                true
            }
            CancelLocation::Missing => false,
        }
    }

    pub fn stats(&self) -> SchedulerStats {
        let inner = self.inner.lock().unwrap();
        let mut s = inner.stats;
        s.running = inner.running.len() as u64;
        s.waiting = inner.waiting.len() as u64;
        let secs = s.started.elapsed().as_secs_f64();
        s.goodput_tokens_per_s = if secs > 0.0 {
            s.decode_tokens as f64 / secs
        } else {
            0.0
        };
        s
    }

    /// One scheduler iteration. Returns number of tokens processed.
    pub fn tick(&self) -> Result<usize> {
        let max_batch = self.config.max_batch.max(1);
        let chunk = self.config.chunk_size.max(1);
        let max_total = self.config.max_total_tokens as u64;
        let prefill_cap = self.config.max_prefill_tokens.max(1);
        let mut guard = self.inner.lock().unwrap();
        let Inner {
            engine,
            running,
            waiting,
            stats,
        } = &mut *guard;

        // Deadlines: drop expired queued requests, finish expired running ones.
        let now = Instant::now();
        waiting.retain(|r| {
            let expired = r.deadline.map(|d| now >= d).unwrap_or(false);
            if expired {
                let _ = r.tx.send(StreamEvent {
                    text: String::new(),
                    finish: true,
                    tokens: 0,
                    logprob: None,
                });
                tracing::info!(req_id = r.id, "request deadline expired in queue");
            }
            !expired
        });
        for r in running.values_mut() {
            if r.deadline.map(|d| now >= d).unwrap_or(false) && r.phase != Phase::Done {
                r.phase = Phase::Done;
                tracing::info!(req_id = r.id, "request deadline expired while running");
            }
        }

        sort_waiting(waiting);
        let mut kv_used: u64 = running.values().map(Request::kv_tokens).sum();

        // Iteration-level admission: priority order, batch slot and KV budget.
        loop {
            let Some(head) = waiting.front() else { break };
            let need = head.kv_tokens();
            let head_key = (head.priority, head.arrival);
            if can_admit(kv_used, need, max_total) && running.len() < max_batch {
                let mut req = waiting.pop_front().unwrap();
                admit(&mut req, engine, stats)?;
                kv_used += req.kv_tokens();
                running.insert(req.id, req);
                continue;
            }
            // Need room: preempt the lowest-priority, newest running request
            // that ranks below the waiting head.
            let victim = running
                .values()
                .filter(|r| victim_cmp((r.priority, r.arrival), head_key) == Ordering::Less)
                .min_by(|a, b| victim_cmp((a.priority, a.arrival), (b.priority, b.arrival)))
                .map(|r| r.id);
            let Some(vid) = victim else { break };
            let mut v = running.remove(&vid).unwrap();
            kv_used = kv_used.saturating_sub(v.kv_tokens());
            let _ = engine.kv_store.free_request(vid);
            // Signal preemption without finishing the stream; generated tokens
            // stay in `v` and are replayed if/when it is re-admitted.
            let _ = v.tx.send(StreamEvent {
                text: String::new(),
                finish: false,
                tokens: 0,
                logprob: None,
            });
            stats.preemptions += 1;
            v.resumed = true;
            tracing::info!(
                req_id = vid, priority = ?v.priority, arrival = v.arrival,
                "preempted request: KV token budget or batch slot exceeded"
            );
            waiting.push_back(v);
        }

        let mut produced = 0usize;
        let mut decode_items: Vec<(u64, DecodeItem)> = Vec::new();
        let mut prefill_left = prefill_cap;
        let ids: Vec<u64> = running.keys().copied().collect();
        for id in ids {
            let req = running.get_mut(&id).unwrap();
            match req.phase {
                Phase::Prefill { next } if next < req.input.len() => {
                    if prefill_left == 0 {
                        continue;
                    }
                    let end = (next + chunk.min(prefill_left)).min(req.input.len());
                    let hidden = engine.prefill_chunk(&req.input[next..end], next, req.id)?;
                    req.hidden = hidden;
                    req.pos = end;
                    req.phase = Phase::Prefill { next: end };
                    let took = end - next;
                    stats.prefill_tokens += took as u64;
                    prefill_left -= took;
                    produced += took;
                }
                Phase::Prefill { .. } => {
                    // Prefill complete: cache the prefix, sample the next token.
                    if req.input.len() == req.tokens.len() {
                        let hash = PagedKvStore::hash_tokens(&req.tokens);
                        let layers = engine.model.config().num_layers;
                        for layer in 0..layers {
                            let blocks = engine
                                .kv_store
                                .tables
                                .get(&(req.id, layer))
                                .map(|t| t.blocks.clone())
                                .unwrap_or_default();
                            if !blocks.is_empty() {
                                engine.kv_store.cache_prefix(hash, layer, blocks)?;
                            }
                        }
                    }
                    let mut logits = engine.logits(&req.hidden);
                    engine.mask_logits(&mut logits);
                    crate::graph::softmax(&mut logits);
                    req.last =
                        crate::sampling::sample(&logits, &req.params, &mut engine.rng, &req.input)
                            as u32;
                    engine.guided_advance(req.last);
                    req.generated.push(req.last);
                    req.input.push(req.last);
                    req.phase = Phase::Decode {
                        pos: req.input.len() - 1,
                    };
                    let text = engine.tokenizer.decode_piece(&[], &req.generated);
                    let stopped = req.observe(&text);
                    let _ = req.tx.send(StreamEvent {
                        text,
                        finish: false,
                        tokens: 1,
                        logprob: None,
                    });
                    if stopped {
                        req.phase = Phase::Done;
                    }
                    produced += 1;
                }
                Phase::Decode { pos } => {
                    if req.generated.len() >= req.max_tokens {
                        req.phase = Phase::Done;
                        continue;
                    }
                    decode_items.push((
                        req.id,
                        DecodeItem {
                            req_id: req.id,
                            token: req.last,
                            pos,
                            params: req.params.clone(),
                            history: req.input.clone(),
                        },
                    ));
                }
                Phase::Done => {}
            }
        }

        if !decode_items.is_empty() {
            stats.batches += 1;
            let mut items: Vec<DecodeItem> =
                decode_items.iter().map(|(_, it)| it.clone()).collect();
            let next_tokens = engine.decode_batch(&mut items)?;
            for ((id, _), next) in decode_items.iter().zip(next_tokens) {
                let req = running.get_mut(id).unwrap();
                req.last = next;
                req.generated.push(next);
                req.input.push(next);
                if let Phase::Decode { pos } = req.phase {
                    req.phase = Phase::Decode { pos: pos + 1 };
                }
                stats.decode_tokens += 1;
                produced += 1;
                let text = engine
                    .tokenizer
                    .decode_piece(&req.generated[..req.generated.len() - 1], &req.generated);
                let stopped = req.observe(&text);
                let _ = req.tx.send(StreamEvent {
                    text,
                    finish: false,
                    tokens: 1,
                    logprob: None,
                });
                if stopped
                    || req.generated.len() >= req.max_tokens
                    || engine.tokenizer.is_special(next)
                {
                    req.phase = Phase::Done;
                }
            }
        }

        let done: Vec<u64> = running
            .iter()
            .filter(|(_, r)| r.phase == Phase::Done)
            .map(|(id, _)| *id)
            .collect();
        for id in done {
            if let Some(req) = running.remove(&id) {
                let _ = engine.kv_store.free_request(id);
                if req.cancelled {
                    tracing::info!(req_id = id, "request cancellation completed");
                }
                let _ = req.tx.send(StreamEvent {
                    text: String::new(),
                    finish: true,
                    tokens: req.generated.len(),
                    logprob: None,
                });
            }
        }
        Ok(produced)
    }

    pub fn run_loop(self: Arc<Self>) {
        std::thread::Builder::new()
            .name("nve-scheduler".into())
            .spawn(move || loop {
                match self.tick() {
                    Ok(0) => std::thread::sleep(Duration::from_millis(self.config.max_wait_ms)),
                    Ok(_) => {}
                    Err(e) => tracing::warn!(error = %e, "scheduler tick failed"),
                }
            })
            .expect("spawn scheduler thread");
    }
}

impl TextGenerator for BatchEngine {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn generate_stream(
        &self,
        prompt: String,
        params: novium_virt_serve::GenParams,
    ) -> Result<mpsc::UnboundedReceiver<StreamEvent>> {
        let tokens = {
            let inner = self.inner.lock().unwrap();
            inner.engine.tokenizer.encode(&prompt)
        };
        let sampling = SamplingParams {
            temperature: params.temperature.unwrap_or(0.8),
            top_k: params.top_k.unwrap_or(40),
            top_p: params.top_p.unwrap_or(0.95),
            min_p: params.min_p.unwrap_or(0.0),
            seed: params.seed.unwrap_or(42),
            repetition_penalty: params.repetition_penalty.unwrap_or(1.0),
            ..SamplingParams::default()
        };
        Ok(self
            .submit_with_stop(
                tokens,
                sampling,
                params.max_tokens.unwrap_or(256),
                params.stop.unwrap_or_default(),
            )
            .1)
    }

    fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let inner = self.inner.lock().unwrap();
        let dim = inner.engine.model.config().embedding_dim;
        texts
            .iter()
            .map(|text| {
                let ids = inner.engine.tokenizer.encode(text);
                let mut sum = vec![0.0f32; dim];
                for id in ids {
                    let e = inner.engine.embed(id);
                    for (s, v) in sum.iter_mut().zip(e.iter()) {
                        *s += v;
                    }
                }
                let n = inner.engine.tokenizer.encode(text).len().max(1) as f32;
                for v in sum.iter_mut() {
                    *v /= n;
                }
                Ok(sum)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_ordering_highest_first_then_fifo() {
        let mut items = vec![
            (Priority::Low, 1u64),
            (Priority::Critical, 5),
            (Priority::Normal, 2),
            (Priority::High, 3),
            (Priority::Critical, 4),
        ];
        items.sort_by(|&a, &b| admission_cmp(a, b));
        assert_eq!(
            items,
            vec![
                (Priority::Critical, 4),
                (Priority::Critical, 5),
                (Priority::High, 3),
                (Priority::Normal, 2),
                (Priority::Low, 1),
            ]
        );
        assert!(Priority::Critical > Priority::High);
        assert_eq!(RequestOptions::default().priority, Priority::Normal);
        assert_eq!(RequestOptions::default().max_tokens, 256);
    }

    #[test]
    fn preemption_victim_is_lowest_priority_newest() {
        let running = [
            (Priority::High, 2u64, 10u64),
            (Priority::Low, 3, 11),
            (Priority::Low, 1, 12),
            (Priority::Normal, 4, 13),
        ];
        let victim = running
            .iter()
            .min_by(|a, b| victim_cmp((a.0, a.1), (b.0, b.1)))
            .unwrap();
        assert_eq!(victim.2, 11); // Low priority, newest arrival
        assert_eq!(
            victim_cmp((Priority::Low, 3), (Priority::High, 2)),
            Ordering::Less
        );
    }

    #[test]
    fn token_budget_forces_preemption() {
        let used = 10u64;
        let need = 10u64;
        let cap = 15u64;
        assert!(!can_admit(used, need, cap));
        // Evict a lower-priority running request holding 10 tokens.
        let used = used - 10;
        assert!(can_admit(used, need, cap));
        assert!(can_admit(0, 15, 15));
        assert!(!can_admit(0, 16, 15));
        assert!(!can_admit(u64::MAX, 1, cap)); // saturating add
    }

    #[test]
    fn cancel_locates_waiting_running_or_missing() {
        let waiting = [1u64, 2];
        let running = [3u64, 4];
        assert_eq!(
            cancel_location(2, &waiting, &running),
            CancelLocation::Waiting
        );
        assert_eq!(
            cancel_location(3, &waiting, &running),
            CancelLocation::Running
        );
        assert_eq!(
            cancel_location(99, &waiting, &running),
            CancelLocation::Missing
        );
    }
}
