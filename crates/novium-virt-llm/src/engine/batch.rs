//! Continuous batching scheduler: chunked prefill, iteration-level decode,
//! streaming responses and prefix-cache aware request admission.

use crate::engine::{DecodeItem, InferenceEngine, KV_TOKENS_PER_BLOCK};
use crate::sampling::SamplingParams;
use anyhow::Result;
use novium_virt_kvcache::PagedKvStore;
use novium_virt_serve::{StreamEvent, TextGenerator};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill { next: usize },
    Decode { pos: usize },
    Done,
}

struct Request {
    id: u64,
    tokens: Vec<u32>,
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
}

impl Request {
    fn observe(&mut self, text: &str) -> bool {
        self.text.push_str(text);
        self.stop.iter().any(|s| !s.is_empty() && self.text.contains(s))
    }
}

pub struct BatchConfig {
    pub max_batch: usize,
    pub chunk_size: usize,
    pub max_wait_ms: u64,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self { max_batch: 32, chunk_size: 512, max_wait_ms: 4 }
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
    stats: Stats,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub requests: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub batches: u64,
    pub cache_hits: u64,
}

impl BatchEngine {
    pub fn new(engine: InferenceEngine, config: BatchConfig) -> Self {
        let model_name = engine.model.config().name.clone();
        Self {
            inner: Mutex::new(Inner {
                engine,
                waiting: VecDeque::new(),
                running: HashMap::new(),
                stats: Stats::default(),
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
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let req = Request {
            id,
            tokens,
            params,
            max_tokens,
            pos: 0,
            generated: Vec::new(),
            last: 0,
            hidden: Vec::new(),
            phase: Phase::Prefill { next: 0 },
            tx,
            prompt_tokens: 0,
            stop,
            text: String::new(),
        };
        let mut inner = self.inner.lock().unwrap();
        inner.waiting.push_back(req);
        inner.stats.requests += 1;
        (id, rx)
    }

    pub fn stats(&self) -> Stats {
        self.inner.lock().unwrap().stats
    }

    /// One scheduler iteration. Returns number of tokens produced.
    pub fn tick(&self) -> Result<usize> {
        let max_batch = self.config.max_batch.max(1);
        let chunk = self.config.chunk_size.max(1);
        let mut guard = self.inner.lock().unwrap();
        let Inner { engine, running, waiting, stats } = &mut *guard;
        while running.len() < max_batch {
            match waiting.pop_front() {
                Some(mut req) => {
                    req.prompt_tokens = req.tokens.len();
                    let layers = engine.model.config().num_layers;
                    let hash = PagedKvStore::hash_tokens(&req.tokens);
                    let mut reused = 0usize;
                    for layer in 0..layers {
                        if let Some(blocks) = engine.kv_store.lookup_prefix(hash, layer) {
                            reused = (blocks.len() * KV_TOKENS_PER_BLOCK).min(req.tokens.len());
                            engine.kv_store.adopt_prefix(req.id, layer, blocks)?;
                        }
                    }
                    if reused > 0 {
                        stats.cache_hits += 1;
                        req.phase = Phase::Prefill { next: reused.saturating_sub(1) };
                        req.pos = reused.saturating_sub(1);
                    }
                    let id = req.id;
                    running.insert(id, req);
                }
                None => break,
            }
        }

        let mut produced = 0usize;
        let mut decode_items: Vec<(u64, DecodeItem)> = Vec::new();
        let ids: Vec<u64> = running.keys().copied().collect();
        for id in ids {
            let req = running.get_mut(&id).unwrap();
            match req.phase {
                Phase::Prefill { next } => {
                    if next < req.tokens.len() {
                        let end = (next + chunk).min(req.tokens.len());
                        let hidden = engine.prefill_chunk(&req.tokens[next..end], next, req.id)?;
                        req.hidden = hidden;
                        req.pos = end;
                        req.phase = Phase::Prefill { next: end };
                        stats.prefill_tokens += (end - next) as u64;
                        produced += end - next;
                    } else {
                        let hash = PagedKvStore::hash_tokens(&req.tokens);
                        let layers = engine.model.config().num_layers;
                        for layer in 0..layers {
                            let blocks = engine.kv_store.tables
                                .get(&(req.id, layer))
                                .map(|t| t.blocks.clone())
                                .unwrap_or_default();
                            if !blocks.is_empty() {
                                engine.kv_store.cache_prefix(hash, layer, blocks)?;
                            }
                        }
                        let mut logits = engine.logits(&req.hidden);
                        crate::graph::softmax(&mut logits);
                        req.last = crate::sampling::sample(
                            &logits, &req.params, &mut engine.rng, &req.tokens,
                        ) as u32;
                        req.generated.push(req.last);
                        req.phase = Phase::Decode { pos: req.tokens.len() };
                        let text = engine.tokenizer.decode_piece(&[], &req.generated);
                        let stopped = req.observe(&text);
                        let _ = req.tx.send(StreamEvent { text, finish: false, tokens: 1, logprob: None });
                        if stopped { req.phase = Phase::Done; }
                        produced += 1;
                    }
                }
                Phase::Decode { pos } => {
                    if req.generated.len() >= req.max_tokens {
                        req.phase = Phase::Done;
                        continue;
                    }
                    decode_items.push((req.id, DecodeItem {
                        req_id: req.id,
                        token: req.last,
                        pos,
                        params: req.params.clone(),
                        history: req.tokens.iter().chain(req.generated.iter()).copied().collect(),
                    }));
                }
                Phase::Done => {}
            }
        }

        if !decode_items.is_empty() {
            stats.batches += 1;
            let mut items: Vec<DecodeItem> = decode_items.iter().map(|(_, it)| it.clone()).collect();
            let next_tokens = engine.decode_batch(&mut items)?;
            for ((id, _), next) in decode_items.iter().zip(next_tokens) {
                let req = running.get_mut(id).unwrap();
                req.last = next;
                req.generated.push(next);
                if let Phase::Decode { pos } = req.phase {
                    req.phase = Phase::Decode { pos: pos + 1 };
                }
                stats.decode_tokens += 1;
                produced += 1;
                let text = engine.tokenizer.decode_piece(
                    &req.generated[..req.generated.len() - 1], &req.generated,
                );
                let stopped = req.observe(&text);
                let _ = req.tx.send(StreamEvent { text, finish: false, tokens: 1, logprob: None });
                if stopped || req.generated.len() >= req.max_tokens || engine.tokenizer.is_special(next) {
                    req.phase = Phase::Done;
                }
            }
        }

        let done: Vec<u64> = running.iter()
            .filter(|(_, r)| r.phase == Phase::Done)
            .map(|(id, _)| *id)
            .collect();
        for id in done {
            if let Some(req) = running.remove(&id) {
                let _ = engine.kv_store.free_request(id);
                let _ = req.tx.send(StreamEvent {
                    text: String::new(), finish: true, tokens: req.generated.len(), logprob: None,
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
        Ok(self.submit_with_stop(
            tokens,
            sampling,
            params.max_tokens.unwrap_or(256),
            params.stop.unwrap_or_default(),
        ).1)
    }
}
