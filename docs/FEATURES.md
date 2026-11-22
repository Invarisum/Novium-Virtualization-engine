# NVE Feature Reference

This is the authoritative, implementation-grounded inventory of NVE features.
Every item marked **shipped** has a real implementation and is covered by
`nve feature-check` (36 checks) or the workspace tests. Items marked
**library-only** exist as tested primitives but are not dispatched by the main
`InferenceEngine` decode loop. **Roadmap** items are not implemented.

Validate on a real model with:

```powershell
nve feature-check --model Qwen3-0.6B-IQ4_NL.gguf
```

## 1. Model & quant support

| Feature | Status | Notes |
|---|---|---|
| GGUF v2/v3 | shipped | all standard quant dequantizers |
| Q4/Q5/Q8, K-quants, IQ, MXFP4/NVFP4, FP8, TQ1/TQ2/BitNet | shipped | f16/bf16 too |
| 69 architecture families in registry | shipped | llama, mistral, qwen2/3, gemma, phi, mixtral, starcoder2, … |
| Real byte-level BPE tokenizer | shipped | merges, scores, byte fallback, specials |
| Vision/audio → token fusion | shipped | registry-level primitives |
| EXL2/AWQ/GPTQ/AQLM/QuIP# (non-GGUF formats) | roadmap | GGUF-only loader today |

## 2. Attention & KV cache

| Feature | Status | Notes |
|---|---|---|
| MHA / GQA paged attention | shipped | correct head mapping (`h / kv_mul`), half-split RoPE |
| MLA (latent KV, absorbed queries) | library-only | module `graph/attention_mla.rs`, no automatic layer dispatch |
| CSA / CSA2 sparse attention | shipped | GGUF `attention.sparse_top_k` triggers it |
| Tiled FlashAttention + online softmax | shipped | variable length, causal |
| Paged KV, copy-on-write prefix sharing | shipped | 8 tokens/block |
| LRU prefix cache (hash-based) | shipped | FNV-1a over token sequence |
| Radix-tree prefix cache | roadmap | flat hash gives exact-match reuse only |
| Q8_0 KV quantization | shipped | ~3.8× smaller KV |
| Per-token KV granularity | roadmap | fixed 8 tokens/block in engine |
| Hierarchical KV spill (host DRAM / SSD) | library-only | `novium-swap` exists but is not wired to the engine |
| Sliding-window bounded replay | library-only | helper math; no engine eviction/re-prefill |
| Hybrid per-layer attention patterns | shipped | `nve.attention_pattern` metadata |

## 3. Sampling & decoding

| Feature | Status | Notes |
|---|---|---|
| Temperature, top-k, top-p, min-p, typical-p | shipped |
| Repetition / frequency / presence penalties, bad words, force tokens | shipped |
| Bounded min-heap top-k (O(V log k)) | shipped |
| Beam search, parallel/gumbel sampling | shipped |
| **DRY** (Don't Repeat Yourself) | shipped | n-gram continuation penalty |
| **XTC** (Exclude Top Choices) | shipped |
| **Mirostat v1 / v2** | shipped | adaptive surprise with stateful mu |
| **Top-A** | shipped |
| **Dynamic Temperature** | shipped | entropy-modulated temperature |
| TFS (Tail-Free Sampling) | shipped as `typical_p` | entropy-distance cutoff |
| Batch-invariant execution | shipped | `NVE_BATCH_INVARIANT=1` forces ordered reductions |
| Deterministic seeded runs | shipped | `SamplingParams::deterministic(seed)`, greedy |
| Speculative decoding | shipped | draft model + adaptive γ + batched verification |
| n-gram / Medusa / EAGLE / MTP speculation | roadmap | no token-ID n-gram matcher or prediction heads |
| Jump-forward decoding | shipped | `GuidedState::forced_tokens()` emits deterministic spans |

## 4. Structured / guided output

| Feature | Status | API |
|---|---|---|
| JSON Schema constrained decoding | shipped | `--guided-json`, `--guided-json-file`, `response_format` |
| Regex constrained decoding | shipped | `--guided-regex`, `response_format` |
| EBNF grammar constrained decoding | shipped | `--guided-ebnf`, `response_format.type=ebnf` |
| Per-request guided state in batches | shipped | no cross-request schema corruption |
| Byte-fallback token handling | shipped | mask validates decoded text, not raw symbols |
| Fail-open on all-masked step | shipped | warns instead of emitting token 0 |
| EBNF syntax supported | shipped | `rule = expr;`, `"terminal"`, `|`, `()`, `? * +`, `[class]`, `{}` |

## 5. Batching & scheduling

| Feature | Status | Notes |
|---|---|---|
| Continuous / iteration-level batching | shipped |
| Chunked prefill, prefill/decode overlap | shipped | decode micro-batches first each tick |
| Priority queues, deadlines, cancellation | shipped |
| KV-token budgets, preemption with resume | shipped |
| Static / micro / selective / speculative-assist / beam-parallel modes | shipped |
| Out-of-order multi-step scheduling | shipped | dependency gating |
| Async priority CPU scheduler | shipped | urgent decode lane / normal prefill lane |
| Zero-overhead CPU scheduler (one step ahead of GPU) | roadmap | kernel-level async exists, not full pipeline lookahead |
| Dynamic SplitFuse | partial | chunked prefill + decode overlap, not fused uniform batches |

## 6. Memory & tiering

| Feature | Status | Notes |
|---|---|---|
| SSD/RAM/device virtual memory, LRU spill | shipped | weight tiering (`--tiered`) on hot path |
| Async swap manager (GPU→Host→SSD) | library-only | `novium-swap`, not engine-dispatched |
| Adaptive hot-expert VRAM pinning | library-only | expert placement plans exist |
| Parallel CPU/GPU cold-expert execution | partial | expert parallel on CPU; no GPU cold-exec coupling |
| `novium-nano` no_std/WASM engine | shipped | separate binary |

## 7. Parallelism & distributed

| Feature | Status | Notes |
|---|---|---|
| TP / PP / DP / EP / CP planner | shipped |
| Tensor-parallel shards + all-reduce / all-gather | shipped | in-graph and cross-node |
| Cross-node layer pipelines | shipped |
| Expert-parallel MoE routing / combine / exchange | shipped |
| NCCL-style collectives (all_reduce, all_gather, broadcast, reduce_scatter, barrier) | shipped | TCP/RDMA |
| PD disaggregation (prefill↔decode KV transfer) | shipped | local + framed TCP |
| Cache-aware load balancer (prefix-hit routing) | roadmap | router has round-robin/least-inflight/etc., no prefix-hit metric |

## 8. Serving API & tooling

| Feature | Status | Notes |
|---|---|---|
| OpenAI `/v1/models`, `/v1/completions`, `/v1/chat/completions` | shipped |
| `/v1/embeddings`, Anthropic `/v1/messages`, Cohere `/v1/rerank` | shipped |
| SSE / WebSocket `/ws` / binary NVP1 | shipped |
| `/health`, `/ready`, `/build`, `/metrics`, `/shutdown` | shipped |
| API-key auth, rate limiting, typed errors, `X-Request-Id` | shipped |
| `nve-gguf inspect\|quantize\|validate` | shipped |
| Tauri desktop UI / built-in coding agent | roadmap |

## 9. NVE-only features

| Feature | Status |
|---|---|
| Device Fusion (`novium-fused0`) over the whole heterogeneous mesh | shipped |
| Shared context fabric (named KV contexts, fork CoW, merge, pub/sub) | shipped |
| Deterministic replay manifests + verifier | shipped |
| Slice compiler (`nve compile`) | shipped |
| Live thermal migration / thermal-aware placement | shipped |
| Virtual accelerator toggle (`novium-emu0`) | shipped |

## 10. Comparison with the 2026 engine landscape

This table is a **capability checklist**, not a performance comparison. "✓" =
shipped in NVE, "◐" = partial/library-only, "—" = not implemented.

| Capability | NVE | vLLM | SGLang | DeepInfer | llama.cpp | Aphrodite |
|---|---|---|---|---|---|---|
| PagedAttention / block tables | ✓ | ✓ | ✓ (RadixAttention) | ✓ | ✓ | ✓ |
| Continuous batching | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ |
| Automatic prefix caching | ✓ | ✓ | ✓ | ✓ | — | ✓ |
| Chunked prefill | ✓ | ✓ | ✓ | ✓ | — | ✓ |
| PD disaggregation | ✓ | ✓ | ✓ | ✓ | — | ✓ |
| Draft-model speculation | ✓ | ✓ | ✓ | DSpark | ✓ | ✓ |
| n-gram / EAGLE / MTP | — | ✓ | ✓ | ✓ | ◐ n-gram | ✓ EAGLE |
| Guided JSON Schema / Regex | ✓ | ✓ | ✓ | ✓ | ◐ GBNF | ◐ |
| EBNF grammars | ✓ | — | — | ✓ | ✓ GBNF | — |
| Jump-forward decoding | ✓ | — | ✓ | — | — | — |
| Multi-LoRA | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| TP / PP / EP / DP | ✓ | ✓ | ✓ | ✓ | ◐ | ✓ |
| SSD/RAM weight tiering | ✓ | ◐ | ◐ | ✓ | ✓ | — |
| Hierarchical KV spill | ◐ | ◐ | ◐ | ✓ | ◐ | — |
| Batch-invariant execution | ✓ | ◐ | ◐ | ✓ | — | — |
| Async CPU scheduler | kernel-level | ◐ | ✓ | ✓ | — | — |
| OpenAI + Anthropic APIs | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Tauri desktop UI / agent | — | — | — | ✓ | — | — |
| GPU-native kernels | fallback only | ✓ | ✓ | ✓ | ✓ | ✓ |

**Honest gaps:** no GPU/NPU-native tuned kernels (host fallbacks only), no
radix-tree prefix cache, no per-token KV blocks, no Tauri UI. These are the
highest-value next steps.

## 11. Proprietary / custom features (CPU worktree)

All features below are implemented on `nve-cpu-perf`; see
[FEATURE_ROADMAP.md](FEATURE_ROADMAP.md) for exact source locations and
honest limitations.

| Feature | Status | Notes |
|---|---|---|
| RAG dataset injection | shipped | `RagStore` prefills a corpus once, archives Q8_0 warm KV, injects it directly into requests |
| Model layer looping | shipped | GGUF `nve.layer_loop="from:to:repeats"`; looped layers reuse weights and KV |
| System RAM caching | shipped | `Model::open_tiered` + CLI `--tiered --ram-cache-mb` (RAM/SSD weight tiering) |
| Integer MAC kernel | shipped | `dot_i16` AVX2 `_mm256_madd_epi16`; exact i32 accumulation |
| KV up to 2M tokens in ~3 GB | shipped | attention-guided compaction keeps ~52K Q8_0 slots; `NVE_MAX_TOKENS` cap 2,097,152. See [KV_COMPACTION.md](KV_COMPACTION.md) |
| Custom KV compressor | shipped | `KvCompressor` trait + `compressor_by_name` (none/fp16/fp8/int8/int4/nvfp4) |
| Warm KV cacher | shipped | portable Q8_0 snapshots, token filters, disk save/load/inject |
| Unified engine control | shipped | `nve control` + `POST /v1/engine/control` (temp, speculation, KV, threads…) |
| Hybrid n-gram speculation | shipped | free hash-based drafting via `SpeculativeConfig.use_ngram` |

## 12. Benchmarks

See [BENCHMARK.md](BENCHMARK.md). Summary on the CPU test host (i5-8500, 6
cores, DDR4-2666): ~110 tok/s prefill, ~16 tok/s decode on Qwen3-0.6B
(clean host, 6 matvec workers).
All four Qwen3 quant files match llama.cpp b12359 logits (cosine
0.9986–0.99999).
