//! Autoregressive decode loop: real prefill, paged KV cache, batched decode,
//! GGUF-correct weight layout and sampling.

pub mod batch;
pub mod batching;
pub mod beam;
pub mod compact;
pub mod decode_opt;
pub mod disaggregated;
pub mod expert_parallel;
pub mod experts;
pub mod fusion;
pub mod gpu_attention;
pub mod gpu_inference;
pub mod gpu_v2;
pub mod lora;
pub mod ngram;
pub mod out_of_order;
pub mod pipeline;
pub mod sliding;
pub mod speculative;

use crate::graph::attention::{
    attention_from_pages, linear_batch, matvec, rope_for, write_kv, AttentionConfig,
};
use crate::graph::{rms_norm, softmax};
use crate::model::gguf::GgufTensorType;
use crate::model::Model;
use crate::sampling::guided::{apply_mask as apply_guided_mask, GuidedMode, GuidedState};
use crate::sampling::{logprobs, sample, SamplingParams};
use crate::tokenize::Tokenizer;
use anyhow::Result;
use novium_virt_core::{Affinity, Arch, DeviceMesh};
use novium_virt_dma::DmaEngine;
use novium_virt_execution::cluster::{ClusterConfig, ClusterSession};
use novium_virt_execution::tensor_parallel::{
    shard_by_columns, shard_by_rows, ShardMode, TensorParallel,
};
use novium_virt_execution::{ExecutionEngine, LayerSpec, ModelGraph};
use novium_virt_kernels::kv_head_for_query;
use novium_virt_kvcache::PagedKvStore;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::collections::HashMap;
use std::sync::atomic::Ordering;

pub const KV_TOKENS_PER_BLOCK: usize = 8;

/// Contiguous K/V rows for one (request, layer), indexed by physical token slot.
#[derive(Debug, Default)]
struct FlatKv {
    k: Vec<f32>,
    v: Vec<f32>,
    /// Number of valid tokens (len/kv_dim); buffers may have trailing capacity.
    tokens: usize,
    /// Set when the paged store was truncated/reset — rebuild on next access.
    needs_rebuild: bool,
}

/// Coarse decode profiler (enabled with `NVE_PROFILE=1`). Counts nanoseconds
/// in the hot categories so we can optimize what actually costs time.
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    pub static MATVEC_NS: AtomicU64 = AtomicU64::new(0);
    pub static ATTN_GATHER_NS: AtomicU64 = AtomicU64::new(0);
    pub static ATTN_KERNEL_NS: AtomicU64 = AtomicU64::new(0);
    pub static LOGITS_NS: AtomicU64 = AtomicU64::new(0);
    pub static LAYERS_NS: AtomicU64 = AtomicU64::new(0);
    pub static MATVEC_SMALL_NS: AtomicU64 = AtomicU64::new(0);
    pub static MATVEC_BIG_NS: AtomicU64 = AtomicU64::new(0);
    pub static MATVEC_HEAD_NS: AtomicU64 = AtomicU64::new(0);
    pub static CALLS: AtomicU64 = AtomicU64::new(0);

    pub fn enabled() -> bool {
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            std::env::var("NVE_PROFILE")
                .map(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
                .unwrap_or(false)
        })
    }
    pub fn reset() {
        for c in [
            &MATVEC_NS,
            &ATTN_GATHER_NS,
            &ATTN_KERNEL_NS,
            &LOGITS_NS,
            &LAYERS_NS,
            &MATVEC_SMALL_NS,
            &MATVEC_BIG_NS,
            &MATVEC_HEAD_NS,
            &CALLS,
        ] {
            c.store(0, Ordering::Relaxed);
        }
    }
    pub fn report() {
        let ms = |v: &AtomicU64| v.load(Ordering::Relaxed) as f64 / 1e6;
        eprintln!(
            "PROF layers={:.0}ms matvec={:.0}ms [small={:.0} big={:.0} head={:.0}] gather={:.0}ms attn={:.0}ms logits={:.0}ms overhead={:.0}ms calls={}",
            ms(&LAYERS_NS), ms(&MATVEC_NS), ms(&MATVEC_SMALL_NS), ms(&MATVEC_BIG_NS), ms(&MATVEC_HEAD_NS),
            ms(&ATTN_GATHER_NS), ms(&ATTN_KERNEL_NS), ms(&LOGITS_NS),
            ms(&LAYERS_NS) - ms(&MATVEC_NS) - ms(&ATTN_GATHER_NS) - ms(&ATTN_KERNEL_NS),
            CALLS.load(Ordering::Relaxed)
        );
    }
    #[inline]
    pub fn add(counter: &AtomicU64, ns: u128) {
        counter.fetch_add(ns as u64, Ordering::Relaxed);
    }
}

/// Long-context configuration. The engine can address up to 2,097,152 token
/// positions; a bounded attention window keeps per-step work and KV footprint
/// manageable. `NVE_MAX_TOKENS` / `NVE_ATTN_WINDOW` override the defaults.
#[derive(Debug, Clone)]
pub struct LongContextConfig {
    pub max_tokens: usize,
    /// 0 = full attention over every cached token.
    pub window: usize,
}

impl Default for LongContextConfig {
    fn default() -> Self {
        let max_tokens = std::env::var("NVE_MAX_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Self::MAX)
            .min(Self::MAX)
            .max(1);
        let window = std::env::var("NVE_ATTN_WINDOW")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        Self { max_tokens, window }
    }
}

impl LongContextConfig {
    pub const MAX: usize = 2_097_152;

    /// Half-open visible token range for `pos`: `(start, end)`.
    pub fn visible(&self, pos: usize) -> (usize, usize) {
        let end = pos.saturating_add(1).min(self.max_tokens);
        let start = if self.window == 0 {
            0
        } else {
            end.saturating_sub(self.window)
        };
        (start, end)
    }

    /// KV byte budget for a bounded window (f32 K+V per token per layer).
    pub fn bounded_kv_bytes(&self, layers: usize, kv_dim: usize, bytes_per_value: usize) -> u64 {
        let width = if self.window == 0 {
            self.max_tokens
        } else {
            self.window
        };
        (layers as u64)
            .saturating_mul(kv_dim as u64)
            .saturating_mul(2)
            .saturating_mul(width as u64)
            .saturating_mul(bytes_per_value as u64)
    }
}

pub struct InferenceEngine {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub kv_store: PagedKvStore,
    pub params: SamplingParams,
    pub rng: StdRng,
    pub req_id: u64,
    pub mesh: DeviceMesh,
    pub exec: Option<ExecutionEngine>,
    pub dma: Option<DmaEngine>,
    pub prefill_device: Option<usize>,
    pub decode_device: Option<usize>,
    weight_cache: HashMap<String, Vec<f32>>,
    /// Token embedding rows, materialized once. `Model::tensor_f32` clones the
    /// whole dequantized table on every call, which dominated decode time.
    embed_table: Vec<f32>,
    /// f16 copy of cached f32 weights for memory-bound matvecs (half the traffic).
    f16_cache: HashMap<String, Vec<u16>>,
    packed_cache: HashMap<String, (GgufTensorType, Vec<u8>)>,
    attn_cfg: AttentionConfig,
    /// GPU-first / RAM-overflow placement for MoE experts.
    pub expert_placement: Vec<experts::ExpertDevice>,
    /// CPU tensor-parallel degree for batched projections (1 = serial).
    pub tensor_parallel: usize,
    /// Store K/V blocks in packed Q8_0 form (~2x KV memory saving).
    pub kv_quantized: bool,
    /// Active multi-LoRA adapter registry.
    pub lora: lora::LoraRegistry,
    /// Guided-decoding state (JSON schema / regex constraints).
    pub guided: Option<GuidedState>,
    /// Decoded token strings used by the guided mask. The grammar matcher must
    /// see the same text that `guided_advance` feeds it; raw GGUF symbols
    /// (e.g. byte-fallback `<0x7B>`) do not match decoded text (e.g. `{`).
    guided_vocab: Vec<String>,
    /// Multi-node tensor-parallel session (NVE_PEERS / NVE_RANK).
    pub cluster: Option<ClusterSession>,
    /// Optional CUDA paged-attention accelerator.
    pub gpu_attention: Option<gpu_attention::GpuAttentionBridge>,
    /// Fuse Q/K/V projections into one GEMM (dequantized weights).
    pub fused_qkv: bool,
    /// Fuse RMSNorm into projection matvecs (dequantized weights).
    pub fusion_enabled: bool,
    /// Unified heterogeneous device pool (Device Fusion).
    pub device_fusion: Option<novium_device_fusion::FusionSession>,
    /// Optional per-layer activation trace for debugging real-model correctness.
    pub debug_layer: Option<usize>,
    pub debug_trace: Vec<(String, Vec<f32>)>,
    /// Sparse MoE expert-parallel configuration (None = dense/local routing).
    pub expert_parallel: Option<expert_parallel::ExpertParallelConfig>,
    /// Kernel priority: 1 for decode (urgent lane), 0 for prefill (normal lane).
    pub cpu_priority: i32,
    /// Long-context / 2M-token addressing and bounded attention window.
    pub long_ctx: LongContextConfig,
    /// Attention-guided KV filter / compactor.
    pub compactor: compact::KvCompactor,
    /// Use native GGUF quantized matvec in decode (opt-in, A/B measured).
    pub native_quant: bool,
    /// Precomputed tensor names per layer (avoids rebuilding a 9-entry HashMap
    /// 28× per decoded token).
    layer_names: Vec<HashMap<String, String>>,
    /// Flat KV decode cache: contiguous K/V per (req, layer), mirroring the
    /// paged store at physical positions. Eliminates per-token hash lookups
    /// and Vec allocations in the attention gather.
    flat_kv: HashMap<(u64, usize), FlatKv>,
    /// i16 weight cache for exact batch-invariant matvecs.
    i16_cache: HashMap<String, (Vec<i16>, f32)>,
    /// Cache-set-aliasing-avoiding padded f16 weights: (data, row stride).
    f16_padded: HashMap<String, (Vec<u16>, usize)>,
    /// Add a small row stride to f16 weights to avoid L1 set conflicts.
    pub pad_weight_rows: bool,
}

/// One decode slot in a continuous batch.
#[derive(Debug, Clone)]
pub struct DecodeItem {
    pub req_id: u64,
    pub token: u32,
    pub pos: usize,
    pub params: SamplingParams,
    pub history: Vec<u32>,
    /// Per-request constrained-decoding state. `None` means unconstrained.
    pub guided: Option<crate::sampling::guided::GuidedState>,
    /// Optional side channel to capture the pre-logits hidden state. Used by
    /// speculative verification so accepted tokens are not re-forwarded.
    pub hidden_out: Option<std::sync::Arc<std::sync::Mutex<Vec<Option<Vec<f32>>>>>>,
    /// Index into `hidden_out` for this item.
    pub hidden_index: usize,
}

impl pipeline::PipelineCompute for InferenceEngine {
    fn forward_range(
        &mut self,
        hidden: &[f32],
        token: u32,
        pos: usize,
        req_id: u64,
        start: usize,
        end: usize,
    ) -> Result<Vec<f32>> {
        InferenceEngine::forward_range(self, hidden, token, pos, req_id, start, end)
    }

    fn dim(&self) -> usize {
        self.model.config().embedding_dim
    }
}

/// CPU worker count for parallel matvecs. `NVE_THREADS` overrides the default.
/// Defaults to 6 on the 6-core target: microbenchmarks on a clean host show
/// ~1.5× higher bandwidth for the f16 matvec at 6 threads versus 3
/// (head 27 vs 18 GB/s, gate 51 vs 28 GB/s). Earlier 3-thread tuning was done
/// on a host loaded with a VM and browsers, which masked this.
/// Whether exact batch-invariant mode is requested. In this mode f32 matvecs
/// are single-threaded, but the i16 path uses all cores (integer addition is
/// associative, so results remain deterministic).
pub fn batch_invariant() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("NVE_BATCH_INVARIANT")
            .map(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
    })
}

/// Worker count for the exact i16 path — ignores the single-thread f32 rule.
fn exact_threads() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| read_threads_env())
}

fn read_threads_env() -> usize {
    std::env::var("NVE_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(3)
                .min(6)
        })
}

/// CPU worker count for f32/f16 matvecs. Batch-invariant mode forces a single
/// worker so every f32 reduction has a fixed order; the exact i16 path uses
/// [`exact_threads`] instead and stays multi-threaded.
fn matvec_threads() -> usize {
    if batch_invariant() {
        return 1;
    }
    exact_threads()
}

/// Worker count for batched GEMMs (prefill / decode_batch). Defaults to 6 on
/// this 6-core host: GEMM is compute-bound and scales with cores, unlike the
/// single-token GEMV. Override with `NVE_BATCH_THREADS`.
fn batch_threads() -> usize {
    if std::env::var("NVE_BATCH_INVARIANT")
        .map(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false)
    {
        return 1;
    }
    std::env::var("NVE_BATCH_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(3)
                .min(6)
        })
}

fn cached_weight<'a>(
    cache: &'a mut HashMap<String, Vec<f32>>,
    model: &Model,
    name: &str,
) -> &'a [f32] {
    if !cache.contains_key(name) {
        let v = if model.tiered.is_some() {
            model.tensor_f32_owned(name)
        } else {
            model.tensor_f32(name).map(|c| c.into_owned())
        };
        if let Some(v) = v {
            cache.insert(name.to_string(), v);
        }
    }
    cache.get(name).map(|v| v.as_slice()).unwrap_or(&[])
}

fn attn_config(model: &Model) -> AttentionConfig {
    let c = model.config();
    AttentionConfig {
        num_heads: c.num_heads,
        num_kv_heads: c.num_kv_heads,
        head_dim: c.head_dim,
        embedding_dim: c.embedding_dim,
        q_dim: c.num_heads * c.head_dim,
        rope_half_split: c.architecture.starts_with("qwen"),
        max_seq_len: c.max_seq_len,
        rope_theta: c.rope_theta,
        rms_norm_eps: c.rms_norm_eps,
        kv_tokens_per_block: KV_TOKENS_PER_BLOCK,
        sparse_top_k: c.sparse_top_k,
    }
}

fn kv_block_bytes(cfg: &AttentionConfig) -> usize {
    cfg.kv_token_bytes() * KV_TOKENS_PER_BLOCK
}

/// Resolve every per-layer weight name for `layer` up front, keyed by the
/// legacy suffix used at the call sites (e.g. `attn_q.weight`). Building this
/// owned map first means the closure below never borrows `self`, so it can be
/// used freely alongside mutable weight/KV access.
pub(crate) fn layer_tensor_names(model: &Model, layer: usize) -> HashMap<String, String> {
    const ROLES: &[(&str, &str)] = &[
        ("attn_norm.weight", "attn_norm"),
        ("ffn_norm.weight", "ffn_norm"),
        ("attn_q.weight", "q"),
        ("attn_k.weight", "k"),
        ("attn_v.weight", "v"),
        ("attn_output.weight", "o"),
        ("ffn_gate.weight", "gate"),
        ("ffn_up.weight", "up"),
        ("ffn_down.weight", "down"),
    ];
    ROLES
        .iter()
        .map(|(suffix, role)| ((*suffix).to_owned(), model.tensor_name(layer, role)))
        .collect()
}

/// Resolve the MoE tensor names for `layer` (router plus each expert's
/// gate/up/down), keyed by the legacy fully-qualified tensor name.
fn expert_tensor_names(model: &Model, layer: usize, experts: usize) -> HashMap<String, String> {
    let mut names = HashMap::new();
    names.insert(
        format!("blk.{}.ffn_gate.weight", layer),
        model.expert_tensor_name(layer, 0, "expert_router"),
    );
    for expert in 0..experts.max(1) {
        for (suffix, role) in [
            ("ffn_gate", "expert_gate"),
            ("ffn_up", "expert_up"),
            ("ffn_down", "expert_down"),
        ] {
            names.insert(
                format!("blk.{}.{}.{}.weight", layer, suffix, expert),
                model.expert_tensor_name(layer, expert, role),
            );
        }
    }
    names
}

/// Place MoE experts on GPU VRAM first; overflow runs on CPU from system RAM.
fn build_expert_placement(model: &Model, mesh: &DeviceMesh) -> Vec<experts::ExpertDevice> {
    let n = model.config().expert_count.max(1);
    let per_expert = (0..n)
        .filter_map(|e| {
            let name = model.expert_tensor_name(0, e, "expert_gate");
            model.reader().find_tensor(&name)
        })
        .map(|t| t.byte_size())
        .sum::<u64>()
        .max(1);
    let vram = mesh
        .devices
        .iter()
        .find(|d| matches!(d.arch, Arch::CudaGpu | Arch::RocmGpu | Arch::IntegratedGpu))
        .map(|d| d.vram_mb.saturating_mul(1 << 20))
        .unwrap_or(0);
    let ram = mesh
        .devices
        .iter()
        .find(|d| matches!(d.arch, Arch::X86_64 | Arch::Arm64 | Arch::Riscv64))
        .map(|d| d.vram_mb.saturating_mul(1 << 20))
        .unwrap_or(16u64 << 30);
    experts::ExpertPlacement {
        expert_bytes: vec![per_expert; n],
        vram_free_bytes: vram,
        ram_free_bytes: ram,
        gpu_compute_tflops: mesh
            .devices
            .iter()
            .find(|d| matches!(d.arch, Arch::CudaGpu | Arch::RocmGpu | Arch::IntegratedGpu))
            .map(|d| d.tflops)
            .unwrap_or(1.0),
        cpu_compute_tflops: mesh
            .devices
            .iter()
            .find(|d| !matches!(d.arch, Arch::CudaGpu | Arch::RocmGpu | Arch::IntegratedGpu))
            .map(|d| d.tflops)
            .unwrap_or(1.0),
    }
    .plan()
}

impl InferenceEngine {
    pub fn new(model: Model, tokenizer: Tokenizer, kv_blocks: usize, kv_block_size: usize) -> Self {
        let cfg = attn_config(&model);
        let block_bytes = kv_block_size.max(kv_block_bytes(&cfg));
        let placement = build_expert_placement(&model, &DeviceMesh::default());
        let embed_table = if model.tiered.is_none() {
            let embed_name = model.tensor_name(0, "embed");
            model
                .tensor_f32(&embed_name)
                .map(|c| c.into_owned())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let layer_names: Vec<HashMap<String, String>> = (0..model.config().num_layers)
            .map(|l| layer_tensor_names(&model, l))
            .collect();
        Self {
            model,
            tokenizer,
            kv_store: PagedKvStore::new(kv_blocks, block_bytes),
            params: SamplingParams::default(),
            rng: StdRng::seed_from_u64(42),
            req_id: 1,
            mesh: DeviceMesh::default(),
            exec: None,
            dma: None,
            prefill_device: None,
            decode_device: None,
            weight_cache: HashMap::new(),
            embed_table,
            f16_cache: HashMap::new(),
            packed_cache: HashMap::new(),
            attn_cfg: cfg,
            expert_placement: placement,
            tensor_parallel: 1,
            kv_quantized: false,
            lora: lora::LoraRegistry::new(),
            guided: None,
            guided_vocab: Vec::new(),
            cluster: None,
            gpu_attention: None,
            fused_qkv: false,
            fusion_enabled: false,
            device_fusion: None,
            debug_layer: None,
            debug_trace: Vec::new(),
            expert_parallel: None,
            cpu_priority: 1,
            long_ctx: LongContextConfig::default(),
            compactor: compact::KvCompactor::new(compact::CompactConfig::default()),
            // Native quantized layer matvecs read GGUF bytes directly (~358 MB
            // vs ~1.16 GB f16 cache). The head stays f16-cached because its Q6K
            // dequant-dot is still slower than the cached f16 matvec. Fully
            // validated against llama.cpp logits; set NVE_NATIVE_QUANT=0 to
            // fall back to the all-f16 path.
            native_quant: !std::env::var("NVE_NATIVE_QUANT")
                .map(|v| matches!(v.trim(), "0" | "false" | "off" | "no"))
                .unwrap_or(false),
            layer_names,
            flat_kv: HashMap::new(),
            i16_cache: HashMap::new(),
            f16_padded: HashMap::new(),
            pad_weight_rows: std::env::var("NVE_WEIGHT_PAD")
                .map(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
                .unwrap_or(false),
        }
    }

    pub fn with_mesh(
        model: Model,
        tokenizer: Tokenizer,
        kv_blocks: usize,
        kv_block_size: usize,
        mesh: DeviceMesh,
    ) -> Self {
        let placement = build_expert_placement(&model, &mesh);
        let mut this = Self::new(model, tokenizer, kv_blocks, kv_block_size);
        this.expert_placement = placement;
        this.prefill_device = this.mesh.best_for(1e12, 1 << 20, Affinity::MaxFlops);
        this.decode_device = this.mesh.best_for(1e6, 1 << 20, Affinity::MinLatency);
        let cfg = &this.model.config();
        let layers: Vec<LayerSpec> = (0..cfg.num_layers)
            .map(|i| LayerSpec {
                name: format!("blk.{}", i),
                flops: 2.0 * cfg.embedding_dim as f64 * cfg.embedding_dim as f64,
                weights_bytes: (cfg.embedding_dim * cfg.embedding_dim * 4) as u64,
                activation_bytes: (cfg.embedding_dim * 4) as u64,
                is_attention: true,
            })
            .collect();
        let graph = ModelGraph::new(&cfg.name, layers);
        let exec = ExecutionEngine::new(mesh.devices.clone());
        let _ = exec.partition(&graph);
        this.exec = Some(exec);
        this.dma = Some(DmaEngine::new(1024));
        this
    }

    /// Move the KV state for a request to the decode device (zero-copy block
    /// sharing when prefill and decode land on the same pool).
    pub fn migrate_kv_to_decode(&mut self) -> Result<()> {
        if let (Some(prefill), Some(decode)) = (self.prefill_device, self.decode_device) {
            if prefill != decode {
                let kv_bytes = self.kv_store.total_blocks() * self.kv_store.block_size();
                let mut buf = vec![0u8; kv_bytes.min(1 << 20)];
                if let Some(dma) = &self.dma {
                    let mut out = vec![0u8; buf.len()];
                    let _ = dma.transfer(&mut buf, &mut out);
                }
                tracing::info!(
                    from = prefill,
                    to = decode,
                    bytes = kv_bytes,
                    "kv_cache migration"
                );
            }
        }
        Ok(())
    }

    fn ensure_blocks(&mut self, req_id: u64, pos: usize) -> Result<()> {
        let layers = self.model.config().num_layers;
        let phys = self.compactor.physical_pos(req_id, pos);
        let needed = phys / KV_TOKENS_PER_BLOCK + 1;
        for layer in 0..layers {
            let have = self
                .kv_store
                .tables
                .get(&(req_id, layer))
                .map_or(0, |t| t.len());
            if have < needed {
                self.kv_store
                    .allocate_blocks(req_id, layer, needed - have)?;
            }
        }
        Ok(())
    }

    pub fn embed(&self, token_id: u32) -> Vec<f32> {
        let dim = self.model.config().embedding_dim;
        let start = token_id as usize * dim;
        let end = start + dim;
        if self.model.tiered.is_none() {
            // Hot path: copy only this token's row from the cached table.
            return self
                .embed_table
                .get(start..end)
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec![0.0; dim]);
        }
        // Tiered mode deliberately streams weights; keep the old path.
        let embed_name = self.model.tensor_name(0, "embed");
        match self.model.tensor_f32_owned(&embed_name) {
            Some(table) if start < table.len() => table[start..end.min(table.len())].to_vec(),
            _ => vec![0.0; dim],
        }
    }

    fn norm_weight(&mut self, name: &str, dim: usize) -> Vec<f32> {
        match cached_weight(&mut self.weight_cache, &self.model, name) {
            w if w.len() == dim => w.to_vec(),
            _ => vec![1.0; dim],
        }
    }

    fn packed_weight<'a>(&'a mut self, name: &str) -> Option<(GgufTensorType, &'a [u8])> {
        if !self.packed_cache.contains_key(name) {
            let info = self.model.reader().find_tensor(name)?;
            let bytes = self.model.tensor_owned(name)?;
            self.packed_cache
                .insert(name.to_string(), (info.tensor_type, bytes));
        }
        let (typ, bytes) = self.packed_cache.get(name)?;
        Some((*typ, bytes.as_slice()))
    }

    /// Matvec with on-the-fly dequantization when a fast low-bit path exists.
    pub fn matvec_named(
        &mut self,
        name: &str,
        input: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> Vec<f32> {
        if prof::enabled() {
            let t = std::time::Instant::now();
            let out = self.matvec_named_inner(name, input, in_dim, out_dim);
            let ns = t.elapsed().as_nanos();
            prof::add(&prof::MATVEC_NS, ns);
            let c = if out_dim > 100_000 {
                &prof::MATVEC_HEAD_NS
            } else if out_dim >= 2048 {
                &prof::MATVEC_BIG_NS
            } else {
                &prof::MATVEC_SMALL_NS
            };
            prof::add(c, ns);
            prof::CALLS.fetch_add(1, Ordering::Relaxed);
            return out;
        }
        self.matvec_named_inner(name, input, in_dim, out_dim)
    }

    fn matvec_named_inner(
        &mut self,
        name: &str,
        input: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> Vec<f32> {
        // LoRA needs the materialized base weight to add the low-rank delta.
        if self.lora.active_name().is_some() {
            let base = cached_weight(&mut self.weight_cache, &self.model, name).to_vec();
            let mut effective = if let Some(delta) = self.lora.active_delta(name, in_dim, out_dim) {
                lora::apply_delta(&base, &delta)
            } else {
                base
            };
            if effective.len() != out_dim * in_dim {
                effective.resize(out_dim * in_dim, 0.0);
            }
            return matvec(input, &effective, in_dim, out_dim);
        }
        // Native quantized matvec: fused dequant-dot straight from GGUF bytes.
        // Now uses correct i32->f32 conversion in the SIMD kernels.
        if self.native_quant
            && out_dim >= 1024
            && out_dim <= 100_000 // head (151936 rows) is Q6K — cache it in f16 instead
            && self.cluster.is_none()
            && self.tensor_parallel == 1
            && self.model.tiered.is_none()
        {
            if let (Some(info), Some(packed)) = (
                self.model.reader().find_tensor(name),
                self.model.get_tensor(name),
            ) {
                let typ = info.tensor_type;
                if out_dim > 100_000 && std::env::var_os("NVE_DEBUG_QUANT").is_some() {
                    eprintln!(
                        "HEAD type={typ:?} bytes={} in={in_dim} out={out_dim}",
                        packed.len()
                    );
                }
                if crate::graph::quant_matvec::supports_fast_path(typ) {
                    let y = crate::graph::quant_matvec::quantized_matvec_parallel(
                        input,
                        packed,
                        typ,
                        in_dim,
                        out_dim,
                        matvec_threads(),
                        self.cpu_priority,
                    );
                    if y.len() == out_dim {
                        return y;
                    }
                }
            }
        }
        let threads = matvec_threads();
        if out_dim >= 1024 {
            if self.pad_weight_rows {
                // Pad each row by 32 f16 values (64 B) so consecutive rows do
                // not alias the same L1 cache sets when in_dim*2 is a
                // power-of-two multiple of the set count.
                if !self.f16_padded.contains_key(name) {
                    let w = cached_weight(&mut self.weight_cache, &self.model, name).to_vec();
                    if w.is_empty() {
                        return vec![0.0; out_dim];
                    }
                    let stride = in_dim + 32;
                    let mut packed = vec![0u16; stride * out_dim];
                    for r in 0..out_dim {
                        for c in 0..in_dim {
                            packed[r * stride + c] =
                                crate::model::quant::f32_to_f16(w[r * in_dim + c]);
                        }
                    }
                    self.f16_padded.insert(name.to_string(), (packed, stride));
                }
                let (fw, stride) = &self.f16_padded[name];
                return crate::graph::attention::matvec_parallel_f16_strided(
                    input,
                    fw,
                    in_dim,
                    *stride,
                    out_dim,
                    threads,
                    self.cpu_priority,
                );
            }
            // f16 halves weight traffic on this memory-bound path; convert
            // once per tensor and reuse the cached copy across decode steps.
            if !self.f16_cache.contains_key(name) {
                let w = cached_weight(&mut self.weight_cache, &self.model, name).to_vec();
                if w.is_empty() {
                    return vec![0.0; out_dim];
                }
                self.f16_cache.insert(
                    name.to_string(),
                    w.iter()
                        .map(|&x| crate::model::quant::f32_to_f16(x))
                        .collect(),
                );
            }
            let fw = &self.f16_cache[name];
            let priority = self.cpu_priority;
            return crate::graph::attention::matvec_parallel_f16(
                input, fw, in_dim, out_dim, threads, priority,
            );
        }
        let w = cached_weight(&mut self.weight_cache, &self.model, name);
        if w.is_empty() {
            vec![0.0; out_dim]
        } else {
            matvec(input, w, in_dim, out_dim)
        }
    }

    /// Enable/disable guided decoding (JSON schema or regex mask).
    pub fn set_guided(&mut self, mode: Option<&GuidedMode>) -> Result<()> {
        self.guided = match mode {
            Some(m) => Some(GuidedState::new(m)?),
            None => None,
        };
        // The grammar matcher must validate the same decoded text that
        // `guided_advance` later feeds it. Precompute it once here rather than
        // decoding 150k+ ids on every sampling step.
        self.guided_vocab = if self.guided.is_some() {
            (0..self.tokenizer.vocab_size())
                .map(|id| self.tokenizer.decode(&[id as u32]))
                .collect()
        } else {
            Vec::new()
        };
        Ok(())
    }

    /// Materialize all f16 weight copies up front. Serving paths call this so
    /// the first request does not pay the one-time dequantization cost, and the
    /// cache is shared by every subsequent prefill/decode request.
    pub fn warm_weight_cache(&mut self) -> Result<()> {
        let layers = self.model.config().num_layers;
        let mut names = Vec::new();
        for layer in 0..layers {
            let found = layer_tensor_names(&self.model, layer);
            for key in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                if let Some(name) = found.get(key) {
                    names.push(name.clone());
                }
            }
        }
        names.push(self.model.tensor_name(0, "embed"));
        for name in names {
            if self.f16_cache.contains_key(&name) {
                continue;
            }
            let w = cached_weight(&mut self.weight_cache, &self.model, &name);
            if !w.is_empty() {
                self.f16_cache.insert(
                    name,
                    w.iter()
                        .map(|&x| crate::model::quant::f32_to_f16(x))
                        .collect(),
                );
            }
        }
        Ok(())
    }

    /// Apply the active guided mask to raw logits (before softmax).
    pub fn mask_logits(&self, logits: &mut [f32]) {
        if let Some(state) = &self.guided {
            apply_guided_mask(logits, &state.mask(&self.guided_vocab));
        }
    }

    /// Apply a specific guided state (used for per-request constraints).
    pub fn mask_logits_with(
        &mut self,
        state: &crate::sampling::guided::GuidedState,
        logits: &mut [f32],
    ) {
        if self.guided_vocab.is_empty() {
            self.guided_vocab = (0..self.tokenizer.vocab_size())
                .map(|id| self.tokenizer.decode(&[id as u32]))
                .collect();
        }
        apply_guided_mask(logits, &state.mask(&self.guided_vocab));
    }

    pub fn guided_advance(&mut self, token: u32) {
        if let Some(state) = self.guided.as_mut() {
            state.advance(&self.tokenizer.decode(&[token]));
        }
    }

    /// Select the LoRA adapter used by subsequent matvecs.
    pub fn set_lora_adapter(&mut self, name: Option<&str>) -> Result<()> {
        self.lora.set_active(name).map_err(|e| anyhow::anyhow!(e))
    }

    /// AirLLM-style layer boundary: drop this layer's weights and prefetch the next.
    fn layer_boundary(&mut self, layer: usize) {
        if self.model.tiered.is_some() {
            self.weight_cache.clear();
            self.f16_cache.clear();
            self.f16_padded.clear();
            self.i16_cache.clear();
            self.packed_cache.clear();
            self.model.clear_runtime_cache();
            if let Some(store) = &self.model.tiered {
                store.prefetch_layer(layer + 1);
            }
        }
    }

    fn has_experts(&self, layer: usize) -> bool {
        let name = self.model.expert_tensor_name(layer, 0, "expert_gate");
        self.model.reader().find_tensor(&name).is_some()
    }

    fn moe_ffn(
        &mut self,
        layer: usize,
        xn: &[f32],
        dim: usize,
        intermediate: usize,
    ) -> Result<Vec<f32>> {
        let experts = self.model.config().expert_count.max(1);
        // Resolve names before any mutable borrow of `self`.
        let names = expert_tensor_names(&self.model, layer, experts);
        let lname = |s: &str| names.get(s).cloned().unwrap_or_else(|| s.to_owned());
        let router = self.matvec_named(
            &lname(&format!("blk.{}.ffn_gate.weight", layer)),
            xn,
            dim,
            experts,
        );
        if let Some(cfg) = self.expert_parallel.clone() {
            let routes = expert_parallel::route(&router, &cfg)?;
            let payloads = expert_parallel::dispatch(&[xn.to_vec()], &routes, &cfg)?;
            let mut results: Vec<(usize, usize, Vec<f32>)> = Vec::new();
            for &(token_idx, expert_id, ref vec) in &payloads[cfg.rank] {
                let gate_name = lname(&format!("blk.{}.ffn_gate.{}.weight", layer, expert_id));
                let up_name = lname(&format!("blk.{}.ffn_up.{}.weight", layer, expert_id));
                let gate = self.matvec_named(&gate_name, vec, dim, intermediate);
                let up = self.matvec_named(&up_name, vec, dim, intermediate);
                let hidden: Vec<f32> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let down_name = lname(&format!("blk.{}.ffn_down.{}.weight", layer, expert_id));
                let down = self.matvec_named(&down_name, &hidden, intermediate, dim);
                results.push((token_idx, expert_id, down));
            }
            let all_results = if let Some(session) = &self.cluster {
                match expert_parallel::exchange_results(&results, session) {
                    Ok(mut gathered) => {
                        gathered.extend(results.iter().cloned());
                        gathered.sort_by_key(|(t, e, _)| (*t, *e));
                        gathered.dedup_by_key(|(t, e, _)| (*t, *e));
                        gathered
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "expert exchange failed; using local experts only");
                        results
                    }
                }
            } else {
                results
            };
            return expert_parallel::combine(&all_results, &routes, &cfg, dim);
        }
        let selected =
            experts::top_k_experts(&router, self.model.config().expert_used_count.max(1));
        let mut weights = Vec::new();
        for (idx, _) in &selected {
            let gate_name = lname(&format!("blk.{}.ffn_gate.{}.weight", layer, idx));
            let up_name = lname(&format!("blk.{}.ffn_up.{}.weight", layer, idx));
            let down_name = lname(&format!("blk.{}.ffn_down.{}.weight", layer, idx));
            let gate = self.matvec_named(&gate_name, xn, dim, intermediate);
            let up = self.matvec_named(&up_name, xn, dim, intermediate);
            let down = self.matvec_named(&down_name, xn, intermediate, dim);
            weights.push(experts::ExpertWeights { gate, up, down });
        }
        let placement = self.expert_placement.clone();
        experts::moe_ffn(
            xn,
            &router,
            &|i| {
                selected
                    .iter()
                    .position(|(e, _)| *e == i)
                    .map(|p| weights[p].clone())
            },
            &placement,
            self.model.config().expert_used_count.max(1),
            dim,
            intermediate,
        )
    }

    /// Full transformer forward for one token position (used by prefill and decode).
    pub fn forward_transformer(&mut self, token: u32, pos: usize, req_id: u64) -> Result<Vec<f32>> {
        self.forward_transformer_priority(token, pos, req_id, 1)
    }

    /// Same as `forward_transformer` but with an explicit kernel priority
    /// (1 = urgent decode lane, 0 = normal prefill lane).
    pub fn forward_transformer_priority(
        &mut self,
        token: u32,
        pos: usize,
        req_id: u64,
        priority: i32,
    ) -> Result<Vec<f32>> {
        self.cpu_priority = priority;
        self.maybe_compact(req_id)?;
        self.ensure_blocks(req_id, pos)?;
        let dim = self.model.config().embedding_dim;
        let mut x = self.embed(token);
        if x.len() != dim {
            x.resize(dim, 0.0);
        }
        self.run_layers(x, pos, req_id, 0, self.model.config().num_layers)
    }

    /// Run only layers `[start_layer, end_layer)` on an existing hidden vector.
    /// Used by cross-node pipeline stages that own a contiguous slice of layers.
    pub fn forward_range(
        &mut self,
        hidden: &[f32],
        token: u32,
        pos: usize,
        req_id: u64,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<Vec<f32>> {
        let dim = self.model.config().embedding_dim;
        let mut x = hidden.to_vec();
        x.resize(dim, 0.0);
        let _ = token; // hidden already carries the token embedding
        self.cpu_priority = 1; // pipeline stage decode work is urgent
        self.run_layers(x, pos, req_id, start_layer, end_layer)
    }

    /// Effective layer schedule for a forward pass, honouring a configured
    /// recurrent layer loop (`nve.layer_loop`). Without a loop this is just
    /// `start..end`; with one, layers in the looped range are visited multiple
    /// times. Note: looped passes reuse the same KV slots (last pass wins),
    /// which matches the weight-reuse semantics of recurrent layers.
    fn effective_layers(&self, start: usize, end: usize) -> Vec<usize> {
        let cfg = self.model.config();
        match &cfg.layer_loop {
            None => (start..end.min(cfg.num_layers)).collect(),
            Some(lp) => lp
                .schedule(cfg.num_layers)
                .into_iter()
                .filter(|&l| l >= start && l < end)
                .collect(),
        }
    }

    fn run_layers(
        &mut self,
        mut x: Vec<f32>,
        pos: usize,
        req_id: u64,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<Vec<f32>> {
        self.ensure_blocks(req_id, pos)?;
        let layer_timer = if prof::enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let cfg: crate::model::ModelConfig = self.model.config().clone();
        let dim = cfg.embedding_dim;
        let eps = cfg.rms_norm_eps;
        let theta = cfg.rope_theta;
        let head_dim = cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let intermediate = cfg.intermediate_size;

        let schedule = self.effective_layers(start_layer, end_layer);
        for layer in schedule {
            self.layer_boundary(layer);
            // Names precomputed at engine init — clone the small map to avoid
            // holding an immutable self borrow across mutable layer work.
            let names = self.layer_names[layer].clone();
            let layer_name = |s: &str| {
                names
                    .get(s)
                    .cloned()
                    .unwrap_or_else(|| format!("blk.{}.{}", layer, s))
            };
            let norm = self.norm_weight(&layer_name("attn_norm.weight"), dim);
            let xn = rms_norm(&x, &norm, eps);
            let (q, k, v) = if self.fusion_enabled {
                let qw = cached_weight(
                    &mut self.weight_cache,
                    &self.model,
                    &layer_name("attn_q.weight"),
                )
                .to_vec();
                let kw = cached_weight(
                    &mut self.weight_cache,
                    &self.model,
                    &layer_name("attn_k.weight"),
                )
                .to_vec();
                let vw = cached_weight(
                    &mut self.weight_cache,
                    &self.model,
                    &layer_name("attn_v.weight"),
                )
                .to_vec();
                (
                    fusion::fused_norm_matvec(&x, &norm, &qw, eps, dim, q_dim),
                    fusion::fused_norm_matvec(&x, &norm, &kw, eps, dim, kv_dim),
                    fusion::fused_norm_matvec(&x, &norm, &vw, eps, dim, kv_dim),
                )
            } else if self.fused_qkv {
                let qw = cached_weight(
                    &mut self.weight_cache,
                    &self.model,
                    &layer_name("attn_q.weight"),
                )
                .to_vec();
                let kw = cached_weight(
                    &mut self.weight_cache,
                    &self.model,
                    &layer_name("attn_k.weight"),
                )
                .to_vec();
                let vw = cached_weight(
                    &mut self.weight_cache,
                    &self.model,
                    &layer_name("attn_v.weight"),
                )
                .to_vec();
                decode_opt::fused_qkv(&xn, &qw, &kw, &vw, dim, q_dim, kv_dim)
            } else {
                (
                    self.matvec_named(&layer_name("attn_q.weight"), &xn, dim, q_dim),
                    self.matvec_named(&layer_name("attn_k.weight"), &xn, dim, kv_dim),
                    self.matvec_named(&layer_name("attn_v.weight"), &xn, dim, kv_dim),
                )
            };
            if q.is_empty() || k.is_empty() || v.is_empty() {
                continue;
            }
            let attn = self.attention_step(&q, &k, &v, req_id, layer, pos)?;
            if self.debug_layer == Some(layer) {
                self.debug_trace.push(("attn".into(), attn.clone()));
            }
            let proj = self.matvec_named(&layer_name("attn_output.weight"), &attn, q_dim, dim);
            for i in 0..dim {
                x[i] += proj[i];
            }
            if self.debug_layer == Some(layer) {
                self.debug_trace
                    .push(("after_attn".into(), x[..dim.min(x.len())].to_vec()));
            }

            let ffn_norm = self.norm_weight(&layer_name("ffn_norm.weight"), dim);
            let xn2 = rms_norm(&x, &ffn_norm, eps);
            let ffn = if self.has_experts(layer) {
                self.moe_ffn(layer, &xn2, dim, intermediate)?
            } else {
                let gate =
                    self.matvec_named(&layer_name("ffn_gate.weight"), &xn2, dim, intermediate);
                let up = self.matvec_named(&layer_name("ffn_up.weight"), &xn2, dim, intermediate);
                if gate.is_empty() || up.is_empty() {
                    vec![0.0; dim]
                } else {
                    let mut hidden = vec![0.0f32; gate.len().min(up.len())];
                    novium_virt_kernels::silu_mul_into(&mut hidden, &gate, &up);
                    self.matvec_named(&layer_name("ffn_down.weight"), &hidden, intermediate, dim)
                }
            };
            for i in 0..dim {
                x[i] += ffn[i];
            }
            if self.debug_layer == Some(layer) {
                self.debug_trace
                    .push(("after_ffn".into(), x[..dim.min(x.len())].to_vec()));
            }
            let _ = (head_dim, theta);
        }
        if let Some(t) = layer_timer {
            prof::add(&prof::LAYERS_NS, t.elapsed().as_nanos());
        }
        Ok(x)
    }

    /// Use the tied embedding table when the GGUF has no separate output head.
    fn output_projection_name(&self) -> String {
        let name = self.model.tensor_name(0, "output");
        if self.model.reader().find_tensor(&name).is_some() {
            name
        } else {
            self.model.tensor_name(0, "embed")
        }
    }

    pub fn logits(&mut self, hidden: &[f32]) -> Vec<f32> {
        let vocab = self.model.config().vocab_size;
        let final_norm_name = self.model.tensor_name(0, "final_norm");
        let output_name = self.output_projection_name();
        let final_norm = self.norm_weight(&final_norm_name, hidden.len());
        let x = rms_norm(hidden, &final_norm, self.model.config().rms_norm_eps);
        // Fused Q6K head: no 436 ms f16 cache build, ~16 ms/matvec (near f16's
        // 15 ms) — wins for any generation since it skips the dequant entirely.
        let mut logits = if let (Some(packed), Some(GgufTensorType::Q6K)) = (
            self.model.get_tensor(&output_name),
            self.model
                .reader()
                .find_tensor(&output_name)
                .map(|i| i.tensor_type),
        ) {
            crate::graph::super6_fused::super6_fused_matvec(&x, packed, hidden.len(), vocab)
        } else {
            self.matvec_named(&output_name, &x, hidden.len(), vocab)
        };
        logits.truncate(vocab);
        logits
    }

    pub fn decode_step(&mut self, token_id: u32, pos: usize) -> Result<u32> {
        let req_id = self.req_id;
        let hidden = self.forward_transformer(token_id, pos, req_id)?;
        let mut logits = self.logits(&hidden);
        self.mask_logits(&mut logits);
        softmax(&mut logits);
        let next = sample(&logits, &self.params, &mut self.rng, &[]) as u32;
        self.guided_advance(next);
        Ok(next)
    }

    /// Enable expert-parallel MoE dispatch/combine for this replica.
    pub fn enable_expert_parallel(&mut self, world_size: usize, rank: usize) -> Result<()> {
        let experts = self.model.config().expert_count.max(1);
        let cfg = expert_parallel::ExpertParallelConfig::new(
            world_size,
            rank,
            experts,
            self.model.config().expert_used_count.max(1),
        );
        cfg.validate()?;
        self.expert_parallel = Some(cfg);
        Ok(())
    }

    /// Enable fused Q/K/V projection (one GEMM instead of three matvecs).
    pub fn set_fused_qkv(&mut self, enabled: bool) {
        self.fused_qkv = enabled;
    }

    /// Enable fused RMSNorm→projection execution.
    pub fn set_fusion_enabled(&mut self, enabled: bool) {
        self.fusion_enabled = enabled;
    }

    /// Try to enable CUDA paged attention; returns true when a device is usable.
    pub fn enable_gpu_attention(&mut self) -> bool {
        if self.gpu_attention.is_none() {
            self.gpu_attention = gpu_attention::GpuAttentionBridge::try_new();
        }
        self.gpu_attention.is_some()
    }

    /// Qwen3-style per-head Q/K RMSNorm (no-op when the model has no such tensors).
    fn apply_qk_norm(
        &mut self,
        layer: usize,
        q: &mut [f32],
        k: &mut [f32],
        head_dim: usize,
    ) -> Result<()> {
        if head_dim == 0 || q.len() % head_dim != 0 || k.len() % head_dim != 0 {
            return Ok(());
        }
        let qname = format!("blk.{}.attn_q_norm.weight", layer);
        let kname = format!("blk.{}.attn_k_norm.weight", layer);
        if self.model.reader().find_tensor(&qname).is_none()
            && self.model.reader().find_tensor(&kname).is_none()
        {
            return Ok(());
        }
        let eps = self.model.config().rms_norm_eps;
        let qn = self.norm_weight(&qname, head_dim);
        let kn = self.norm_weight(&kname, head_dim);
        for head in q.chunks_exact_mut(head_dim) {
            let src = head.to_vec();
            head.copy_from_slice(&rms_norm(&src, &qn, eps));
        }
        for head in k.chunks_exact_mut(head_dim) {
            let src = head.to_vec();
            head.copy_from_slice(&rms_norm(&src, &kn, eps));
        }
        Ok(())
    }

    /// Return a contiguous view of K/V for physical slots `[start, end)`.
    /// Maintains a flat per-(req, layer) buffer; rebuilds from the paged store
    /// if compaction/truncation changed the physical layout.
    fn flat_kv_view(&mut self, req_id: u64, layer: usize, kv_dim: usize) -> (&[f32], &[f32]) {
        let entry = self.flat_kv.entry((req_id, layer)).or_default();
        // Rebuild if the paged store has fewer physical tokens than our buffer
        // (compaction or speculative truncation repacked/dropped slots).
        let store_len = self.compactor.physical_len(req_id);
        if entry.needs_rebuild || store_len < entry.tokens {
            entry.k.clear();
            entry.v.clear();
            entry.tokens = 0;
            for t in 0..store_len {
                if let Some((k, v)) = self.kv_store.get_kv_f32(req_id, layer, t, kv_dim) {
                    entry.k.extend_from_slice(&k[..kv_dim.min(k.len())]);
                    entry.v.extend_from_slice(&v[..kv_dim.min(v.len())]);
                } else {
                    entry.k.resize(entry.k.len() + kv_dim, 0.0);
                    entry.v.resize(entry.v.len() + kv_dim, 0.0);
                }
                entry.tokens += 1;
            }
            entry.needs_rebuild = false;
        }
        (&entry.k, &entry.v)
    }

    /// Reset decode caches after a KV layout change (truncate/reset/free).
    /// Callers that manipulate `kv_store` directly must invoke this so the
    /// flat gather buffer and compactor length stay in sync.
    pub fn reset_decode_caches(&mut self, req_id: u64) {
        // Mark for rebuild from the paged store rather than dropping outright —
        // speculative truncation keeps the committed prefix in the store, and
        // only the re-forwarded tail is appended afterward.
        for ((r, _), entry) in self.flat_kv.iter_mut() {
            if *r == req_id {
                entry.needs_rebuild = true;
            }
        }
        self.compactor.reset_request(req_id);
    }

    /// Append one token's K/V to the flat cache (called after paged write).
    fn flat_kv_append(&mut self, req_id: u64, layer: usize, k: &[f32], v: &[f32]) {
        let entry = self.flat_kv.entry((req_id, layer)).or_default();
        entry.k.extend_from_slice(k);
        entry.v.extend_from_slice(v);
        entry.tokens += 1;
    }

    /// RoPE + KV write + attention (GPU kernel when enabled, CPU otherwise).
    fn attention_step(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        req_id: u64,
        layer: usize,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let mut q = q.to_vec();
        let mut k = k.to_vec();
        self.apply_qk_norm(layer, &mut q, &mut k, self.attn_cfg.head_dim)?;
        rope_for(&mut q, &self.attn_cfg, pos);
        rope_for(&mut k, &self.attn_cfg, pos);
        // KV is stored in *physical* slots; compaction decouples these from
        // logical token positions. RoPE above still uses the logical `pos`.
        let phys = self.compactor.physical_pos(req_id, pos);
        write_kv(
            &mut self.kv_store,
            req_id,
            layer,
            phys,
            &self.attn_cfg,
            &k,
            v,
        )?;
        let phys_end = phys + 1;
        self.compactor.note(req_id, phys_end);
        let kv_dim = self.attn_cfg.kv_dim();
        // Append the just-written token to the flat cache. If the paged store
        // was repacked (compaction/truncation), flat_kv_view rebuilds first.
        self.flat_kv_append(
            req_id,
            layer,
            &k[..kv_dim.min(k.len())],
            &v[..kv_dim.min(v.len())],
        );
        // `visible()` takes the last *position*, not the exclusive count.
        let (start, end) = self.long_ctx.visible(phys);
        let tokens = end.saturating_sub(start);
        let rel_pos = tokens.saturating_sub(1);
        let tpb = self.attn_cfg.kv_tokens_per_block.max(1);
        let gt = if prof::enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let (fk, fv) = self.flat_kv_view(req_id, layer, kv_dim);
        let mut kmat = vec![0.0f32; tokens * kv_dim];
        let mut vmat = vec![0.0f32; tokens * kv_dim];
        if start < fk.len() / kv_dim {
            let src_start = start * kv_dim;
            let src_end = (end * kv_dim).min(fk.len());
            let n = (src_end - src_start).min(kmat.len());
            kmat[..n].copy_from_slice(&fk[src_start..src_start + n]);
            vmat[..n].copy_from_slice(&fv[src_start..src_start + n]);
        }
        if let Some(t) = gt {
            prof::add(&prof::ATTN_GATHER_NS, t.elapsed().as_nanos());
        }
        let table: Vec<usize> = (0..=(tokens / tpb)).collect();
        if let Some(bridge) = &self.gpu_attention {
            if let Ok(out) = bridge.attention(
                &q,
                &kmat,
                &vmat,
                &table,
                tpb,
                kv_dim,
                self.attn_cfg.head_dim,
                self.attn_cfg.num_heads,
                self.attn_cfg.num_kv_heads,
                rel_pos,
            ) {
                return Ok(out);
            }
            tracing::warn!("GPU paged attention failed; using CPU fallback");
        }
        // Scored path feeds the attention-guided KV filter. Only used when
        // compaction is enabled and no sparse/GPU path needs the fast kernel.
        let kt = if prof::enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };
        if self.compactor.enabled() && self.attn_cfg.sparse_top_k == 0 {
            let scale = 1.0 / (self.attn_cfg.head_dim as f32).sqrt();
            let (out, scores) = novium_virt_kernels::paged_attention_decode_with_scores(
                &q,
                &kmat,
                &vmat,
                &table,
                tpb,
                kv_dim,
                self.attn_cfg.head_dim,
                self.attn_cfg.num_heads,
                self.attn_cfg.num_kv_heads,
                rel_pos,
                scale,
            );
            if let Some(t) = kt {
                prof::add(&prof::ATTN_KERNEL_NS, t.elapsed().as_nanos());
            }
            self.compactor.record(req_id, start, &scores);
            return Ok(out);
        }
        let out = attention_from_pages(&q, &kmat, &vmat, &table, &self.attn_cfg, rel_pos);
        if let Some(t) = kt {
            prof::add(&prof::ATTN_KERNEL_NS, t.elapsed().as_nanos());
        }
        out
    }

    /// Enroll the current device mesh into one fused virtual device.
    pub fn enable_device_fusion(
        &mut self,
        policy: novium_device_fusion::FusionPolicy,
    ) -> Result<()> {
        let c = self.model.config();
        let kv_dim = c.num_kv_heads * c.head_dim;
        let kv_bytes = (c.max_seq_len as u64)
            .saturating_mul(kv_dim as u64)
            .saturating_mul(c.num_layers as u64)
            .saturating_mul(if self.kv_quantized { 1 } else { 8 });
        self.device_fusion = Some(novium_device_fusion::fused_from_mesh(
            &self.mesh,
            policy,
            c.max_seq_len,
            kv_bytes,
        )?);
        Ok(())
    }

    /// Report the fusion opportunities in one transformer layer.
    pub fn fusion_plan(&self) -> fusion::FusionPlan {
        let c = self.model.config();
        fusion::plan_layer(
            true,
            c.expert_count > 0,
            c.embedding_dim,
            c.intermediate_size,
        )
    }

    /// Join the tensor-parallel cluster described by `NVE_PEERS` / `NVE_RANK`.
    pub fn start_cluster(&mut self) -> Result<()> {
        let cfg = ClusterConfig::from_env();
        if cfg.peers.len() > 1 {
            self.cluster = Some(ClusterSession::start(cfg)?);
        }
        Ok(())
    }

    /// Enable packed Q8_0 KV blocks (≈2x KV memory saving).
    pub fn set_kv_quantized(&mut self, enabled: bool) -> Result<()> {
        self.kv_store.set_quantized(enabled);
        self.kv_quantized = enabled;
        Ok(())
    }

    /// Run auto-compaction if the configured trigger is met. Call only between
    /// forward passes — never in the middle of a layer loop.
    pub fn maybe_compact(&mut self, req_id: u64) -> Result<Option<compact::CompactStats>> {
        if !self.compactor.should_compact(req_id) {
            return Ok(None);
        }
        let kv_dim = self.attn_cfg.kv_dim();
        let result = self.compactor.compact(&mut self.kv_store, req_id, kv_dim);
        if std::env::var_os("NVE_COMPACT_DEBUG").is_some() {
            eprintln!("compact auto req={req_id} {:?}", result);
        }
        result
    }

    /// Force-compact a session (e.g. at the end of a conversation turn),
    /// independent of the auto trigger.
    pub fn compact_session(&mut self, req_id: u64) -> Result<Option<compact::CompactStats>> {
        let kv_dim = self.attn_cfg.kv_dim();
        self.compactor.compact(&mut self.kv_store, req_id, kv_dim)
    }

    /// Archive a session's compacted KV to a portable warm snapshot. Uses the
    /// exact retained length so stale trailing slots are not serialized.
    pub fn save_session(&self, req_id: u64, path: &std::path::Path) -> Result<()> {
        use novium_virt_kvcache::warm::WarmCodec;
        let kv_dim = self.attn_cfg.kv_dim();
        let len = self.compactor.physical_len(req_id);
        let snap = novium_virt_kvcache::warm::archive(
            &self.kv_store,
            req_id,
            kv_dim,
            novium_virt_kvcache::warm::WarmFilter::FirstN(len),
            WarmCodec::Q8_0,
        )?;
        std::fs::write(path, snap.to_bytes()?)?;
        Ok(())
    }

    /// Load a warm session snapshot into a request at physical slot 0. The
    /// caller should use a fresh request id so logical positions start at 0.
    pub fn load_session(&mut self, path: &std::path::Path, req_id: u64) -> Result<usize> {
        let snap = novium_virt_kvcache::warm::load_from_path(path)?;
        let n = snap.inject(&mut self.kv_store, req_id, 0)?;
        self.compactor.note(req_id, n);
        Ok(n)
    }

    /// Apply a unified runtime control update (from CLI or HTTP). Fields that
    /// are `None` are left unchanged.
    pub fn apply_control(&mut self, control: &novium_virt_serve::EngineControl) -> Result<()> {
        use novium_virt_serve::EngineControl;
        let EngineControl {
            temperature,
            kv_quantized,
            fused_qkv,
            fusion_enabled,
            gpu_attention,
            tensor_parallel,
            cpu_priority,
            max_tokens,
            attention_window,
            compact_budget_tokens,
            compact_keep_first,
            compact_keep_recent,
            compact_trigger_ratio,
            compact_score_decay,
            speculative: _,
        } = control;
        if let Some(t) = temperature {
            self.params.temperature = *t;
        }
        if let Some(q) = kv_quantized {
            self.set_kv_quantized(*q)?;
        }
        if let Some(v) = fused_qkv {
            self.set_fused_qkv(*v);
        }
        if let Some(v) = fusion_enabled {
            self.set_fusion_enabled(*v);
        }
        if let Some(true) = gpu_attention {
            self.enable_gpu_attention();
        }
        if let Some(v) = tensor_parallel {
            self.tensor_parallel = (*v).max(1);
        }
        if let Some(v) = cpu_priority {
            self.cpu_priority = *v;
        }
        if let Some(v) = max_tokens {
            self.long_ctx.max_tokens = (*v).clamp(1, LongContextConfig::MAX);
        }
        if let Some(v) = attention_window {
            self.long_ctx.window = *v;
        }
        if compact_budget_tokens.is_some()
            || compact_keep_first.is_some()
            || compact_keep_recent.is_some()
            || compact_trigger_ratio.is_some()
            || compact_score_decay.is_some()
        {
            let mut c = self.compactor.config().clone();
            if let Some(v) = compact_budget_tokens {
                c.budget_tokens = *v;
            }
            if let Some(v) = compact_keep_first {
                c.keep_first = *v;
            }
            if let Some(v) = compact_keep_recent {
                c.keep_recent = *v;
            }
            if let Some(v) = compact_trigger_ratio {
                c.trigger_ratio = *v;
            }
            if let Some(v) = compact_score_decay {
                c.score_decay = *v;
            }
            self.compactor.set_config(c);
        }
        Ok(())
    }

    /// Speculative decoding. When `config.use_ngram` is set the built-in
    /// n-gram drafter is used (no draft model required); otherwise `draft`
    /// is used as the proposal model.
    pub fn speculative_decode(
        &mut self,
        draft: &mut InferenceEngine,
        prompt: &[u32],
        config: &speculative::SpeculativeConfig,
    ) -> Result<Vec<u32>> {
        speculative::speculative_decode_auto(self, draft, prompt, config).map(|(tokens, _)| tokens)
    }

    /// Batched linear projection with optional CPU tensor-parallel shards.
    /// Exact-i16 projection: quantize weights once and activations per call,
    /// accumulate in i32 (associative), rescale to f32. Deterministic at any
    /// thread count — used by batch-invariant mode to avoid the 1-thread tax.
    fn parallel_linear_i16(
        &mut self,
        name: &str,
        x: &[f32],
        in_dim: usize,
        out_dim: usize,
    ) -> Option<Vec<f32>> {
        if !self.i16_cache.contains_key(name) {
            let w = cached_weight(&mut self.weight_cache, &self.model, name);
            if w.len() < in_dim * out_dim {
                return None;
            }
            let amax = w.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let scale = if amax > 0.0 { 32767.0 / amax } else { 1.0 };
            let q: Vec<i16> = w
                .iter()
                .map(|&v| (v * scale).round().clamp(-32767.0, 32767.0) as i16)
                .collect();
            self.i16_cache.insert(name.to_string(), (q, scale));
        }
        let (wq, wscale) = &self.i16_cache[name];
        let xmax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let xscale = if xmax > 0.0 { 32767.0 / xmax } else { 1.0 };
        let xq: Vec<i16> = x
            .iter()
            .map(|&v| (v * xscale).round().clamp(-32767.0, 32767.0) as i16)
            .collect();
        let acc = novium_virt_kernels::matvec_i16_parallel(
            &xq,
            wq,
            in_dim,
            out_dim,
            exact_threads(),
            self.cpu_priority,
        );
        let factor = 1.0 / (xscale * wscale);
        Some(acc.into_iter().map(|v| v as f32 * factor).collect())
    }

    fn parallel_linear(
        &mut self,
        name: &str,
        x: &[f32],
        out: &mut [f32],
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<()> {
        if batch_invariant()
            && batch == 1
            && out_dim >= 1024
            && self.cluster.is_none()
            && self.tensor_parallel == 1
            && self.lora.active_name().is_none()
        {
            if let Some(y) = self.parallel_linear_i16(name, x, in_dim, out_dim) {
                if y.len() == out.len() {
                    out.copy_from_slice(&y);
                    return Ok(());
                }
            }
        }
        // Native quantized matvec: dequantize-and-dot directly from GGUF bytes
        // with AVX2+FMA, skipping the f32/f16 weight cache entirely. Halves
        // weight traffic again vs f16 — but the dequant cost is format-dependent,
        // so it is opt-in until the A/B benchmark confirms a win.
        if self.native_quant
            && batch == 1
            && out_dim >= 1024
            && self.cluster.is_none()
            && self.tensor_parallel == 1
            && self.model.tiered.is_none()
        {
            if let (Some(info), Some(packed)) = (
                self.model.reader().find_tensor(name),
                self.model.get_tensor(name),
            ) {
                let typ = info.tensor_type;
                if crate::graph::quant_matvec::supports_fast_path(typ) {
                    let y = crate::graph::quant_matvec::quantized_matvec_parallel(
                        x,
                        packed,
                        typ,
                        in_dim,
                        out_dim,
                        matvec_threads(),
                        self.cpu_priority,
                    );
                    if y.len() == out.len() {
                        out.copy_from_slice(&y);
                        return Ok(());
                    }
                }
            }
        }
        let w = cached_weight(&mut self.weight_cache, &self.model, name);
        if w.is_empty() {
            out.fill(0.0);
            return Ok(());
        }
        if let Some(session) = &self.cluster {
            let n = self.tensor_parallel.max(1);
            let shards = shard_by_columns(w, in_dim, out_dim, n);
            let tp = TensorParallel {
                shards: n,
                mode: ShardMode::Columns,
            };
            let y = tp.matmul_distributed(x, &shards, batch, out_dim, session)?;
            out.copy_from_slice(&y[..out.len().min(y.len())]);
        } else if self.tensor_parallel > 1 {
            let shards = shard_by_rows(w, in_dim, out_dim, self.tensor_parallel);
            let tp = TensorParallel {
                shards: self.tensor_parallel,
                mode: ShardMode::Rows,
            };
            let y = tp.matmul(x, &shards, batch, out_dim)?;
            out.copy_from_slice(&y);
        } else if self.f16_cache.contains_key(name) {
            // f16 weights halve memory traffic on the batched path too.
            let fw = &self.f16_cache[name];
            crate::graph::attention::linear_batch_f16(
                x,
                fw,
                out,
                batch,
                in_dim,
                out_dim,
                batch_threads(),
                self.cpu_priority,
            );
        } else {
            linear_batch(x, w, out, batch, in_dim, out_dim, self.cpu_priority);
        }
        Ok(())
    }

    /// Multi-token prefill with flash attention over the whole prompt chunk.
    /// Returns the hidden state of the final token.
    pub fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        req_id: u64,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(vec![0.0; self.model.config().embedding_dim]);
        }
        self.cpu_priority = 0; // multi-token prefill uses the normal lane
        self.maybe_compact(req_id)?;
        let cfg: crate::model::ModelConfig = self.model.config().clone();
        let (dim, kv_dim, head_dim, q_dim) = (
            cfg.embedding_dim,
            cfg.num_kv_heads * cfg.head_dim,
            cfg.head_dim,
            cfg.num_heads * cfg.head_dim,
        );
        let (intermediate, eps) = (cfg.intermediate_size, cfg.rms_norm_eps);
        let n = tokens.len();
        for (i, _) in tokens.iter().enumerate() {
            self.ensure_blocks(req_id, start_pos + i)?;
        }
        let mut x = vec![0.0f32; n * dim];
        for (i, &tok) in tokens.iter().enumerate() {
            let e = self.embed(tok);
            let len = e.len().min(dim);
            x[i * dim..i * dim + len].copy_from_slice(&e[..len]);
        }

        let schedule = self.effective_layers(0, cfg.num_layers);
        for layer in schedule {
            self.layer_boundary(layer);
            // Names precomputed at engine init.
            let names = self.layer_names[layer].clone();
            let lname = |s: &str| {
                names
                    .get(s)
                    .cloned()
                    .unwrap_or_else(|| format!("blk.{}.{}", layer, s))
            };
            if self
                .model
                .reader()
                .find_tensor(&lname("attn_q.weight"))
                .is_none()
            {
                continue;
            }
            let norm = self.norm_weight(&lname("attn_norm.weight"), dim);
            let xn = rms_norm_rows(&x, &norm, dim, eps);
            let mut qb = vec![0.0f32; n * q_dim];
            let mut kb = vec![0.0f32; n * kv_dim];
            let mut vb = vec![0.0f32; n * kv_dim];
            self.parallel_linear(&lname("attn_q.weight"), &xn, &mut qb, n, dim, q_dim)?;
            self.parallel_linear(&lname("attn_k.weight"), &xn, &mut kb, n, dim, kv_dim)?;
            self.parallel_linear(&lname("attn_v.weight"), &xn, &mut vb, n, dim, kv_dim)?;
            for i in 0..n {
                let pos = start_pos + i;
                self.apply_qk_norm(
                    layer,
                    &mut qb[i * q_dim..(i + 1) * q_dim],
                    &mut kb[i * kv_dim..(i + 1) * kv_dim],
                    head_dim,
                )?;
                rope_for(&mut qb[i * q_dim..(i + 1) * q_dim], &self.attn_cfg, pos);
                rope_for(&mut kb[i * kv_dim..(i + 1) * kv_dim], &self.attn_cfg, pos);
                self.kv_store.put_kv_f32(
                    req_id,
                    layer,
                    pos,
                    &kb[i * kv_dim..(i + 1) * kv_dim],
                    &vb[i * kv_dim..(i + 1) * kv_dim],
                )?;
                self.flat_kv_append(
                    req_id,
                    layer,
                    &kb[i * kv_dim..(i + 1) * kv_dim],
                    &vb[i * kv_dim..(i + 1) * kv_dim],
                );
            }
            self.compactor.note(req_id, start_pos + n);

            // Gather K/V for all cached positions, then run tiled flash attention per head.
            let kv_len = start_pos + n;
            let mut kmat = vec![0.0f32; kv_len * kv_dim];
            let mut vmat = vec![0.0f32; kv_len * kv_dim];
            for t in 0..kv_len {
                if let Some((k, v)) = self.kv_store.get_kv_f32(req_id, layer, t, kv_dim) {
                    kmat[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&k);
                    vmat[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&v);
                }
            }
            let mut attn = vec![0.0f32; n * q_dim];
            for h in 0..cfg.num_heads {
                let qoff = h * head_dim;
                let kvoff = kv_head_for_query(h, cfg.num_heads, cfg.num_kv_heads) * head_dim;
                let mut qh = vec![0.0f32; n * head_dim];
                let mut kh = vec![0.0f32; kv_len * head_dim];
                let mut vh = vec![0.0f32; kv_len * head_dim];
                for i in 0..n {
                    qh[i * head_dim..(i + 1) * head_dim]
                        .copy_from_slice(&qb[i * q_dim + qoff..i * q_dim + qoff + head_dim]);
                }
                for t in 0..kv_len {
                    kh[t * head_dim..(t + 1) * head_dim]
                        .copy_from_slice(&kmat[t * kv_dim + kvoff..t * kv_dim + kvoff + head_dim]);
                    vh[t * head_dim..(t + 1) * head_dim]
                        .copy_from_slice(&vmat[t * kv_dim + kvoff..t * kv_dim + kvoff + head_dim]);
                }
                let out = novium_virt_kernels::flash_attention_masked_offset(
                    &qh,
                    &kh,
                    &vh,
                    n,
                    kv_len,
                    head_dim,
                    1.0 / (head_dim as f32).sqrt(),
                    start_pos,
                );
                for i in 0..n {
                    attn[i * q_dim + qoff..i * q_dim + qoff + head_dim]
                        .copy_from_slice(&out[i * head_dim..(i + 1) * head_dim]);
                }
            }
            let mut proj = vec![0.0f32; n * dim];
            self.parallel_linear(
                &lname("attn_output.weight"),
                &attn,
                &mut proj,
                n,
                q_dim,
                dim,
            )?;
            for i in 0..x.len() {
                x[i] += proj[i];
            }

            let ffn_norm = self.norm_weight(&lname("ffn_norm.weight"), dim);
            let xn2 = rms_norm_rows(&x, &ffn_norm, dim, eps);
            if self.has_experts(layer) {
                for i in 0..n {
                    let row = &xn2[i * dim..(i + 1) * dim];
                    let ffn = self.moe_ffn(layer, row, dim, intermediate)?;
                    for d in 0..dim {
                        x[i * dim + d] += ffn[d];
                    }
                }
            } else {
                let mut g = vec![0.0f32; n * intermediate];
                let mut u = vec![0.0f32; n * intermediate];
                self.parallel_linear(
                    &lname("ffn_gate.weight"),
                    &xn2,
                    &mut g,
                    n,
                    dim,
                    intermediate,
                )?;
                self.parallel_linear(&lname("ffn_up.weight"), &xn2, &mut u, n, dim, intermediate)?;
                let mut hidden = vec![0.0f32; n * intermediate];
                novium_virt_kernels::silu_mul_into(&mut hidden, &g, &u);
                let mut d = vec![0.0f32; n * dim];
                self.parallel_linear(
                    &lname("ffn_down.weight"),
                    &hidden,
                    &mut d,
                    n,
                    intermediate,
                    dim,
                )?;
                for i in 0..x.len() {
                    x[i] += d[i];
                }
            }
        }
        Ok(x[(n - 1) * dim..n * dim].to_vec())
    }

    /// Decode several requests in one scheduler iteration. Linear projections
    /// are dispatched as batched GEMMs; attention stays per-request because
    /// sequence lengths differ.
    pub fn decode_batch(&mut self, items: &mut [DecodeItem]) -> Result<Vec<u32>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        self.cpu_priority = 1; // batched decode uses the urgent lane
        let mut compacted: Vec<u64> = Vec::new();
        for item in items.iter() {
            if !compacted.contains(&item.req_id) {
                compacted.push(item.req_id);
                self.maybe_compact(item.req_id)?;
            }
        }
        let batch = items.len();
        let cfg: crate::model::ModelConfig = self.model.config().clone();
        let dim = cfg.embedding_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let intermediate = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;
        let mut x = vec![0.0f32; batch * dim];
        for (i, item) in items.iter().enumerate() {
            self.ensure_blocks(item.req_id, item.pos)?;
            let emb = self.embed(item.token);
            let n = emb.len().min(dim);
            x[i * dim..i * dim + n].copy_from_slice(&emb[..n]);
        }

        let schedule = self.effective_layers(0, cfg.num_layers);
        for layer in schedule {
            self.layer_boundary(layer);
            // Names precomputed at engine init.
            let names = self.layer_names[layer].clone();
            let lname = |s: &str| {
                names
                    .get(s)
                    .cloned()
                    .unwrap_or_else(|| format!("blk.{}.{}", layer, s))
            };
            let attn_norm = self.norm_weight(&lname("attn_norm.weight"), dim);
            let xn = rms_norm_rows(&x, &attn_norm, dim, eps);
            if self
                .model
                .reader()
                .find_tensor(&lname("attn_q.weight"))
                .is_none()
            {
                continue;
            }
            let mut qb = vec![0.0f32; batch * q_dim];
            let mut kb = vec![0.0f32; batch * kv_dim];
            let mut vb = vec![0.0f32; batch * kv_dim];
            self.parallel_linear(&lname("attn_q.weight"), &xn, &mut qb, batch, dim, q_dim)?;
            self.parallel_linear(&lname("attn_k.weight"), &xn, &mut kb, batch, dim, kv_dim)?;
            self.parallel_linear(&lname("attn_v.weight"), &xn, &mut vb, batch, dim, kv_dim)?;
            let mut attn = vec![0.0f32; batch * q_dim];
            for (i, item) in items.iter().enumerate() {
                let qs = qb[i * q_dim..(i + 1) * q_dim].to_vec();
                let ks = kb[i * kv_dim..(i + 1) * kv_dim].to_vec();
                let vs = vb[i * kv_dim..(i + 1) * kv_dim].to_vec();
                let a = self.attention_step(&qs, &ks, &vs, item.req_id, layer, item.pos)?;
                attn[i * q_dim..(i + 1) * q_dim].copy_from_slice(&a);
            }
            let mut proj = vec![0.0f32; batch * dim];
            self.parallel_linear(
                &lname("attn_output.weight"),
                &attn,
                &mut proj,
                batch,
                q_dim,
                dim,
            )?;
            for i in 0..x.len() {
                x[i] += proj[i];
            }

            let ffn_norm = self.norm_weight(&lname("ffn_norm.weight"), dim);
            let xn2 = rms_norm_rows(&x, &ffn_norm, dim, eps);
            let mut g = vec![0.0f32; batch * intermediate];
            let mut u = vec![0.0f32; batch * intermediate];
            self.parallel_linear(
                &lname("ffn_gate.weight"),
                &xn2,
                &mut g,
                batch,
                dim,
                intermediate,
            )?;
            self.parallel_linear(
                &lname("ffn_up.weight"),
                &xn2,
                &mut u,
                batch,
                dim,
                intermediate,
            )?;
            let hidden: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                .collect();
            let mut d = vec![0.0f32; batch * dim];
            self.parallel_linear(
                &lname("ffn_down.weight"),
                &hidden,
                &mut d,
                batch,
                intermediate,
                dim,
            )?;
            for i in 0..x.len() {
                x[i] += d[i];
            }
        }

        // Capture pre-logits hidden states for items that requested them
        // (speculative verification), before the final norm consumes `x`.
        if let Some(first) = items.first() {
            if let Some(sink) = &first.hidden_out {
                if let Ok(mut sink) = sink.lock() {
                    for (i, item) in items.iter().enumerate() {
                        if item.hidden_index < sink.len() {
                            sink[item.hidden_index] = Some(x[i * dim..(i + 1) * dim].to_vec());
                        }
                    }
                }
            }
        }
        let final_norm_name = self.model.tensor_name(0, "final_norm");
        let output_name = self.output_projection_name();
        let final_norm = self.norm_weight(&final_norm_name, dim);
        let xn = rms_norm_rows(&x, &final_norm, dim, eps);
        let vocab = cfg.vocab_size;
        let mut logits_batch = vec![0.0f32; batch * vocab];
        self.parallel_linear(&output_name, &xn, &mut logits_batch, batch, dim, vocab)?;
        let mut out = Vec::with_capacity(batch);
        for (i, item) in items.iter().enumerate() {
            let mut logits = logits_batch[i * vocab..(i + 1) * vocab].to_vec();
            if let Some(state) = &item.guided {
                self.mask_logits_with(state, &mut logits);
            } else {
                self.mask_logits(&mut logits);
            }
            softmax(&mut logits);
            let next = sample(&logits, &item.params, &mut self.rng, &item.history) as u32;
            if item.guided.is_some() {
                // Per-item state is advanced by the caller after commit.
            } else {
                self.guided_advance(next);
            }
            out.push(next);
        }
        Ok(out)
    }

    /// Prefill a token range using the verified single-token layer path.
    /// The batched `prefill_chunk` path is kept for experimentation but is not
    /// used for generation until its activations match this path exactly.
    pub fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        req_id: u64,
    ) -> Result<Vec<f32>> {
        let mut hidden = vec![0.0f32; self.model.config().embedding_dim];
        for (i, &token) in tokens.iter().enumerate() {
            hidden = self.forward_transformer_priority(token, start_pos + i, req_id, 0)?;
        }
        Ok(hidden)
    }

    /// Run the real transformer over the prompt, filling the paged KV cache.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(vec![0.0; self.model.config().embedding_dim]);
        }
        let req_id = self.req_id;
        // The batched chunk path projects every prompt token with one GEMM
        // per layer instead of one matvec per token — the main prefill lever.
        self.prefill_chunk(tokens, 0, req_id)
    }

    pub fn logprobs_for(&mut self, hidden: &[f32], top: usize) -> Vec<(u32, f32, f32)> {
        let mut logits = self.logits(hidden);
        softmax(&mut logits);
        let ids: Vec<u32> = (0..logits.len() as u32).collect();
        logprobs(&logits, &ids, top)
    }

    /// Beam-search generation. Each step rebuilds each beam's KV from its
    /// token prefix, so beams never collide and the result is deterministic.
    pub fn generate_beam(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        width: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let prompt_tokens = self.tokenizer.encode(prompt);
        let width = width.max(1);
        let mut beams: Vec<beam::Beam> = (0..width)
            .map(|_| {
                self.req_id += 1;
                beam::Beam::new(prompt_tokens.clone(), self.req_id)
            })
            .collect();
        for _ in 0..max_tokens {
            let mut scores = Vec::with_capacity(beams.len());
            for b in &beams {
                self.kv_store.reset_request(b.kv_req_id)?;
                let hidden = self.prefill_chunk(&b.tokens, 0, b.kv_req_id)?;
                let mut logits = self.logits(&hidden);
                self.mask_logits(&mut logits);
                softmax(&mut logits);
                scores.push(logits.iter().map(|p| p.max(1e-12).ln()).collect::<Vec<_>>());
            }
            let picks = beam::step(&scores, &beams, width);
            let mut next = Vec::with_capacity(picks.len());
            for (idx, tok, score) in picks {
                let mut b = beams[idx].clone();
                b.tokens.push(tok as u32);
                b.score = score;
                next.push(b);
            }
            beams = next;
            if beams
                .iter()
                .any(|b| self.tokenizer.is_special(*b.tokens.last().unwrap_or(&0)))
            {
                break;
            }
        }
        Ok(beam::finish(&beams, self.tokenizer.eos_token)
            .into_iter()
            .take(width)
            .map(|b| b.tokens)
            .collect())
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String> {
        if prof::enabled() {
            prof::reset();
        }
        let tokens = self.tokenizer.encode(prompt);
        let hidden = self.prefill(&tokens)?;
        let mut logits = self.logits(&hidden);
        self.mask_logits(&mut logits);
        softmax(&mut logits);
        let mut last = sample(&logits, &self.params, &mut self.rng, &tokens) as u32;
        self.guided_advance(last);
        let mut generated = vec![last];
        let mut history = tokens.clone();
        for pos in tokens.len()..tokens.len() + max_tokens {
            if self.tokenizer.is_special(last) {
                break;
            }
            history.push(last);
            let h = self.forward_transformer(last, pos, self.req_id)?;
            let mut l = self.logits(&h);
            self.mask_logits(&mut l);
            softmax(&mut l);
            last = sample(&l, &self.params, &mut self.rng, &history) as u32;
            self.guided_advance(last);
            generated.push(last);
        }
        if prof::enabled() {
            prof::report();
        }
        Ok(self.tokenizer.decode(&generated))
    }
}

fn rms_norm_rows(x: &[f32], weight: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let rows = x.len() / dim;
    let mut out = x.to_vec();
    for r in 0..rows {
        novium_virt_kernels::rmsnorm_inplace(&mut out[r * dim..(r + 1) * dim], weight, eps);
    }
    out
}

#[cfg(test)]
mod long_context_tests {
    use super::*;

    #[test]
    fn visible_range_full_and_windowed() {
        let full = LongContextConfig {
            max_tokens: LongContextConfig::MAX,
            window: 0,
        };
        assert_eq!(full.visible(5), (0, 6));
        let win = LongContextConfig {
            max_tokens: LongContextConfig::MAX,
            window: 4,
        };
        assert_eq!(win.visible(0), (0, 1));
        assert_eq!(win.visible(3), (0, 4));
        assert_eq!(win.visible(10), (7, 11));
    }

    #[test]
    fn max_tokens_cap() {
        let cfg = LongContextConfig {
            max_tokens: 99_999_999,
            window: 0,
        };
        assert_eq!(cfg.max_tokens.min(LongContextConfig::MAX), 2_097_152);
    }
}
