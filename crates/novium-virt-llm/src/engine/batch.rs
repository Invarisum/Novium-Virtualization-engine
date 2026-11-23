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
    /// Per-request constrained decoding (JSON schema / regex).
    pub guided: Option<novium_virt_serve::GuidedSpec>,
}

impl Default for RequestOptions {
    fn default() -> Self {
        Self {
            priority: Priority::Normal,
            max_tokens: 256,
            stop: Vec::new(),
            deadline_ms: None,
            guided: None,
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
    /// Per-request constrained-decoding state, independent of the engine global.
    guided: Option<crate::sampling::guided::GuidedState>,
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

/// Tuning knobs for overlapped prefill/decode scheduling.
///
/// Decode is protected from starvation by large prefills: every iteration
/// emits at least one decode micro-batch, while the remaining token budget
/// is shared with adaptive prefill chunks.
#[derive(Debug, Clone)]
pub struct OverlapConfig {
    /// Upper bound on the number of decode requests in one micro-batch.
    pub decode_micro_batch: usize,
    /// Lower bound for an adaptive prefill chunk.
    pub prefill_chunk_min: usize,
    /// Upper bound for an adaptive prefill chunk.
    pub prefill_chunk_max: usize,
    /// Tokens reserved each tick for decode (caps decode micro-batches).
    pub decode_token_reserve: usize,
    /// Fraction of the remaining budget routed to prefill (0.0..=1.0).
    pub prefill_share: f64,
}

impl Default for OverlapConfig {
    fn default() -> Self {
        Self {
            decode_micro_batch: 8,
            prefill_chunk_min: 64,
            prefill_chunk_max: 512,
            decode_token_reserve: 1024,
            prefill_share: 0.6,
        }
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
    /// Overlapped prefill/decode scheduling parameters.
    pub overlap: OverlapConfig,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            max_batch: 32,
            chunk_size: 512,
            max_wait_ms: 4,
            max_total_tokens: 1 << 20,
            max_prefill_tokens: 8192,
            overlap: OverlapConfig::default(),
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

/// The deterministic schedule for a single [`BatchEngine::tick`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TickPlan {
    /// Per-chunk prefill token budgets, in execution order. Their sum is
    /// always <= the budget handed to [`plan_iteration`].
    pub prefill_chunks: Vec<usize>,
    /// Request counts for each decode micro-batch, in execution order.
    pub decode_micro_batches: Vec<usize>,
}

/// Append prefill chunks that cover at most `budget` tokens (and at most
/// `remaining`), with an adaptive chunk size clamped to the configured
/// `[prefill_chunk_min, prefill_chunk_max]` range. `prefill_share` scales the
/// chunk target, so a smaller share yields smaller, more frequent chunks.
fn push_prefill_chunks(out: &mut Vec<usize>, remaining: usize, budget: usize, cfg: &OverlapConfig) {
    if remaining == 0 || budget == 0 {
        return;
    }
    let min_chunk = cfg.prefill_chunk_min.max(1);
    let max_chunk = cfg.prefill_chunk_max.max(min_chunk);
    let share = cfg.prefill_share.clamp(0.0, 1.0);
    let target = (budget as f64 * share) as usize;
    let chunk = target.clamp(min_chunk, max_chunk).max(1);

    let mut left = remaining.min(budget);
    while left > 0 {
        if left <= max_chunk {
            // Avoid a tiny trailing chunk by folding it into the previous
            // chunk when that stays within the configured maximum.
            if left < min_chunk {
                if let Some(last) = out.last_mut() {
                    if last.saturating_add(left) <= max_chunk {
                        *last += left;
                        break;
                    }
                }
            }
            out.push(left);
            break;
        }
        out.push(chunk);
        left -= chunk;
    }
}

/// Pure, deterministic planner for one scheduler iteration.
///
/// * When `decode_ready > 0` at least one decode micro-batch is always emitted
///   (protected decode latency). Its size is
///   `min(decode_ready, decode_micro_batch)`, shrunk to fit
///   `decode_token_reserve` but never below a single request — this is the
///   "decode runs even smaller" behaviour when the budget is tight.
/// * The rest of the `budget` is split by `prefill_share`: one part funds
///   adaptive prefill chunks, the other funds further decode micro-batches
///   (which are additionally capped by the remaining decode token reserve).
///
/// The function has no side effects and is safe to unit-test in isolation.
pub fn plan_iteration(
    prefill_remaining: usize,
    decode_ready: usize,
    cfg: &OverlapConfig,
    budget: usize,
) -> TickPlan {
    let mut plan = TickPlan {
        prefill_chunks: Vec::new(),
        decode_micro_batches: Vec::new(),
    };
    let micro = cfg.decode_micro_batch.max(1);
    let reserve = cfg.decode_token_reserve;
    let share = cfg.prefill_share.clamp(0.0, 1.0);

    if decode_ready == 0 {
        // No decode work: the entire budget may go to prefill.
        push_prefill_chunks(&mut plan.prefill_chunks, prefill_remaining, budget, cfg);
        return plan;
    }

    // 1) Protected first decode micro-batch: always at least one request.
    let first = decode_ready.min(micro).min(reserve.max(1)).max(1);
    plan.decode_micro_batches.push(first);

    // 2) Split what is left between prefill and additional decode.
    let remaining = budget.saturating_sub(first);
    let prefill_budget = (remaining as f64 * share) as usize;
    let mut decode_extra = remaining
        .saturating_sub(prefill_budget)
        .min(reserve.saturating_sub(first));

    // 3) Additional decode micro-batches from the decode side of the split.
    let mut left = decode_ready - first;
    while left > 0 && decode_extra > 0 {
        let n = left.min(micro).min(decode_extra);
        if n == 0 {
            break;
        }
        plan.decode_micro_batches.push(n);
        left -= n;
        decode_extra -= n;
    }

    // 4) Adaptive prefill chunks from the prefill side of the split.
    push_prefill_chunks(
        &mut plan.prefill_chunks,
        prefill_remaining,
        prefill_budget,
        cfg,
    );

    plan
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
        let guided = match &options.guided {
            Some(novium_virt_serve::GuidedSpec::Json(schema)) => {
                match crate::sampling::guided::GuidedState::new(
                    &crate::sampling::guided::GuidedMode::Json(schema.clone()),
                ) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        tracing::warn!(error = %e, "invalid JSON guided schema; ignoring");
                        None
                    }
                }
            }
            Some(novium_virt_serve::GuidedSpec::Regex(pattern)) => {
                match crate::sampling::guided::GuidedState::new(
                    &crate::sampling::guided::GuidedMode::Regex(pattern.clone()),
                ) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        tracing::warn!(error = %e, "invalid regex guided pattern; ignoring");
                        None
                    }
                }
            }
            Some(novium_virt_serve::GuidedSpec::Ebnf(grammar)) => {
                match crate::sampling::guided::GuidedState::new(
                    &crate::sampling::guided::GuidedMode::Ebnf(grammar.clone()),
                ) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        tracing::warn!(error = %e, "invalid EBNF grammar; ignoring");
                        None
                    }
                }
            }
            None => None,
        };
        let req = Request {
            id,
            tokens,
            input,
            params,
            guided,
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
        let budget = prefill_cap;

        // Snapshot the work available this tick. Decode-ready requests are
        // ordered by priority then arrival so the most important ones decode
        // first; request ids are sorted for deterministic execution.
        let mut ids: Vec<u64> = running.keys().copied().collect();
        ids.sort_unstable();
        let mut prefill_remaining = 0usize;
        let mut decode_ready: Vec<(u64, Priority, u64)> = Vec::new();
        for &id in &ids {
            let req = running.get(&id).unwrap();
            match req.phase {
                Phase::Prefill { next } if next < req.input.len() => {
                    prefill_remaining += req.input.len() - next;
                }
                Phase::Decode { .. } if req.generated.len() < req.max_tokens => {
                    decode_ready.push((id, req.priority, req.arrival));
                }
                _ => {}
            }
        }
        decode_ready.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));
        let plan = plan_iteration(
            prefill_remaining,
            decode_ready.len(),
            &self.config.overlap,
            budget,
        );

        // --- Decode micro-batches FIRST: protect decode latency --------------
        let mut cursor = 0usize;
        for &size in &plan.decode_micro_batches {
            if cursor >= decode_ready.len() {
                break;
            }
            let take = size.min(decode_ready.len() - cursor);
            let mut pairs: Vec<(u64, DecodeItem)> = Vec::with_capacity(take);
            for &(id, _, _) in &decode_ready[cursor..cursor + take] {
                if let Some(req) = running.get(&id) {
                    if let Phase::Decode { pos } = req.phase {
                        pairs.push((
                            id,
                            DecodeItem {
                                req_id: id,
                                token: req.last,
                                pos,
                                params: req.params.clone(),
                                history: req.input.clone(),
                                guided: req.guided.clone(),
                                hidden_out: None,
                                hidden_index: 0,
                            },
                        ));
                    }
                }
            }
            cursor += take;
            if pairs.is_empty() {
                continue;
            }

            stats.batches += 1;
            let mut items: Vec<DecodeItem> = pairs.iter().map(|(_, it)| it.clone()).collect();
            let next_tokens = match engine.decode_batch(&mut items) {
                Ok(v) => v,
                Err(e) => {
                    // A failed micro-batch must not kill the scheduler. Its
                    // requests simply stay decode-ready for the next tick.
                    tracing::warn!(
                        error = %e,
                        count = pairs.len(),
                        "decode micro-batch failed; leaving requests for the next tick"
                    );
                    continue;
                }
            };
            for ((id, _), next) in pairs.iter().zip(next_tokens.iter()) {
                let req = match running.get_mut(id) {
                    Some(r) => r,
                    None => continue,
                };
                if !matches!(req.phase, Phase::Decode { .. }) {
                    continue;
                }
                let next = *next;
                if let Some(state) = req.guided.as_mut() {
                    state.advance(&engine.tokenizer.decode(&[next]));
                }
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
            // If decode_batch returned fewer tokens than requested, the
            // unmatched requests keep their phase and decode again next tick.
        }

        // --- Prefill chunks: overlap with the decode work just performed -----
        let mut chunks = plan.prefill_chunks.into_iter();
        for &id in &ids {
            let req = match running.get_mut(&id) {
                Some(r) => r,
                None => continue,
            };
            let next = match req.phase {
                Phase::Prefill { next } => next,
                _ => continue,
            };
            if next >= req.input.len() {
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
                if let Some(state) = req.guided.as_ref() {
                    engine.mask_logits_with(state, &mut logits);
                } else {
                    engine.mask_logits(&mut logits);
                }
                crate::graph::softmax(&mut logits);
                req.last =
                    crate::sampling::sample(&logits, &req.params, &mut engine.rng, &req.input)
                        as u32;
                if let Some(state) = req.guided.as_mut() {
                    state.advance(&engine.tokenizer.decode(&[req.last]));
                } else {
                    engine.guided_advance(req.last);
                }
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
                continue;
            }

            // Still prefilling: consume as many planned chunks as needed to
            // finish this request (or until the plan is exhausted).
            loop {
                let Some(chunk) = chunks.next() else { break };
                let chunk = chunk.max(1);
                let req = match running.get_mut(&id) {
                    Some(r) => r,
                    None => break,
                };
                let next = match req.phase {
                    Phase::Prefill { next } => next,
                    _ => break,
                };
                if next >= req.input.len() {
                    break;
                }
                let end = (next + chunk).min(req.input.len());
                let hidden = engine.prefill_tokens(&req.input[next..end], next, req.id)?;
                req.hidden = hidden;
                req.pos = end;
                req.phase = Phase::Prefill { next: end };
                let took = end - next;
                stats.prefill_tokens += took as u64;
                produced += took;
                if end >= req.input.len() {
                    break;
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
            dry_multiplier: params.dry_multiplier.unwrap_or(0.0),
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: if params.dry_multiplier.unwrap_or(0.0) > 0.0 {
                256
            } else {
                0
            },
            xtc_probability: params.xtc_probability.unwrap_or(0.0),
            xtc_threshold: params.xtc_threshold.unwrap_or(0.1),
            mirostat: params.mirostat.unwrap_or(0),
            mirostat_tau: params.mirostat_tau.unwrap_or(5.0),
            mirostat_eta: params.mirostat_eta.unwrap_or(0.1),
            mirostat_mu: std::cell::Cell::new(0.0),
            top_a: params.top_a.unwrap_or(0.0),
            dynatemp_min: params.dynatemp_min.unwrap_or(0.0),
            dynatemp_max: params.dynatemp_max.unwrap_or(1.0),
            dynatemp_exponent: params.dynatemp_exponent.unwrap_or(1.0),
            ..SamplingParams::default()
        };
        Ok(self
            .submit_with_options(
                tokens,
                sampling,
                RequestOptions {
                    max_tokens: params.max_tokens.unwrap_or(256),
                    stop: params.stop.unwrap_or_default(),
                    guided: params.guided,
                    ..RequestOptions::default()
                },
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

    fn apply_control(&self, control: novium_virt_serve::EngineControl) -> Result<()> {
        let mut inner = self.inner.lock().unwrap();
        inner.engine.apply_control(&control)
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

    // --- plan_iteration -----------------------------------------------------

    #[test]
    fn decode_always_gets_a_slot_even_when_budget_is_tight() {
        let cfg = OverlapConfig::default();
        // Zero budget: decode still runs, prefill cannot.
        let plan = plan_iteration(1_000, 10, &cfg, 0);
        assert_eq!(plan.decode_micro_batches[0], 8.min(10).min(1024).max(1));
        assert!(plan.prefill_chunks.is_empty());

        // Reserve smaller than the micro-batch: shrink the first batch to fit.
        let tight = OverlapConfig {
            decode_token_reserve: 2,
            ..OverlapConfig::default()
        };
        let plan = plan_iteration(1_000, 10, &tight, 1_000);
        assert_eq!(plan.decode_micro_batches[0], 2);

        // A zero reserve still emits a single decode request.
        let zero = OverlapConfig {
            decode_token_reserve: 0,
            ..OverlapConfig::default()
        };
        let plan = plan_iteration(1_000, 10, &zero, 1_000);
        assert_eq!(plan.decode_micro_batches[0], 1);
    }

    #[test]
    fn prefill_chunks_are_clamped_to_configured_range() {
        let cfg = OverlapConfig::default(); // min 64, max 512, share 0.6

        // Large budget: chunks saturate the configured maximum.
        let plan = plan_iteration(100_000, 0, &cfg, 100_000);
        assert!(!plan.prefill_chunks.is_empty());
        assert_eq!(plan.prefill_chunks[0], 512);
        assert!(plan.prefill_chunks.iter().all(|&n| n <= 512));

        // A tiny share drives the adaptive target below the minimum, so the
        // first chunk is clamped up to prefill_chunk_min.
        let tiny_share = OverlapConfig {
            prefill_share: 0.0001,
            prefill_chunk_min: 128,
            prefill_chunk_max: 512,
            ..OverlapConfig::default()
        };
        let plan = plan_iteration(10_000, 0, &tiny_share, 10_000);
        assert_eq!(plan.prefill_chunks[0], 128);
        assert!(plan
            .prefill_chunks
            .iter()
            .all(|&n| (128..=512).contains(&n)));

        // Prefill never consumes more than the budget.
        let plan = plan_iteration(10_000, 4, &cfg, 5_000);
        assert!(plan.prefill_chunks.iter().sum::<usize>() <= 5_000);
    }

    #[test]
    fn budget_is_split_between_prefill_and_decode() {
        let cfg = OverlapConfig::default();
        let budget = 10_000;
        let plan = plan_iteration(100_000, 100, &cfg, budget);

        let prefill_sum: usize = plan.prefill_chunks.iter().sum();
        let decode_sum: usize = plan.decode_micro_batches.iter().sum();
        assert_eq!(decode_sum, 100); // every decode-ready request is served
        assert!(prefill_sum <= budget);

        // prefill_share of the budget left after the protected first decode
        // micro-batch is routed to prefill.
        let remaining = budget - plan.decode_micro_batches[0];
        let expected_prefill = (remaining as f64 * cfg.prefill_share) as usize;
        assert_eq!(prefill_sum, expected_prefill);
    }

    #[test]
    fn zero_prefill_routes_only_to_decode() {
        let cfg = OverlapConfig::default();
        let plan = plan_iteration(0, 5, &cfg, 1_000);
        assert!(plan.prefill_chunks.is_empty());
        assert_eq!(plan.decode_micro_batches, vec![5]);

        let plan = plan_iteration(0, 0, &cfg, 1_000);
        assert!(plan.prefill_chunks.is_empty());
        assert!(plan.decode_micro_batches.is_empty());
    }

    #[test]
    fn many_decode_requests_split_into_micro_batches() {
        let cfg = OverlapConfig {
            decode_micro_batch: 4,
            decode_token_reserve: 100,
            ..OverlapConfig::default()
        };
        let plan = plan_iteration(0, 10, &cfg, 1_000);
        assert_eq!(plan.decode_micro_batches, vec![4, 4, 2]);
        assert_eq!(plan.decode_micro_batches.iter().sum::<usize>(), 10);
    }
}
