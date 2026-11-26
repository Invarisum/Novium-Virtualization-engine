# Changelog

All notable changes to the Novium Virtualization Engine (NVE) are documented
in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](docs/SEMVER.md).

## [1.1] - 2026-11-25

### Added

- `cxx/cuda/vecopt.cu`: original IQ4_NL planar GEMV (fp16 block scales + int8
  codebook values, register PRMT lookup), Q6K planar head GEMV, fused QKV and
  gate/up + SwiGLU kernels, small-M verification GEMMs, device argmax, and an
  8-warp long-context attention variant — all written from the requirements in
  `REVERSE_ENGINEERING.md`, no source copied from other engines.
- GPU speculative decode: n-gram suffix drafting with acceptance-EMA gate,
  greedy-exact verification in one batched pass, ~90 tok/s on repetitive text.
- `docs/BENCHMARK.md`: full GPU/CPU benchmark table, isolated CPU dot A/B
  harness results, and the measured rejected-alternatives ledger.
- `RENAMES.md` dictionary applied to engine symbols (`dot_nonlinear4_*`,
  `super6_fused*`, `byte8_*`, `unpack_super_scale_min`, `CODEBOOK_*` / `GRID_*`);
  `vecopt` and external GGUF/cubin names preserved.

### Changed

- GPU decode 36.7 → ~80 tok/s (~1.27× llama.cpp CUDA); prefill ~521 tok/s.
- CPU + GPU engines are now distinct: GPU uses vecopt low-bit kernels, CPU keeps
  the parity-exact i16 dot (honest 47% of llama.cpp CPU on the i5-8500 box).
- Head stays quantized on GPU (Q6K planar) instead of f16; unused device embed
  buffer removed.

### Fixed

- Nibble ordering in the IQ4_NL planar repack (GGUF byte `j` holds values `j`
  and `j+16`), Q6K block offsets, PRMT selector mod-8 behavior, and byte-vs-
  element KV view strides.
- Device argmax parameter order (was causing illegal-address on decode).

## [Unreleased]

### Added

- Extended samplers: DRY, XTC, Mirostat v1/v2, Top-A, dynamic temperature,
  batch-invariant mode (`NVE_BATCH_INVARIANT=1`), plus CLI flags.
- EBNF grammar guided decoding (`--guided-ebnf`, `response_format.type=ebnf`)
  and jump-forward decoding (`GuidedState::forced_tokens()`).
- `docs/FEATURES.md`: authoritative feature inventory and an honest comparison
  matrix against vLLM, SGLang, DeepInfer, llama.cpp and Aphrodite.
- HTTP guided decoding: `response_format` on chat/completions and
  `output_format` on messages are parsed into per-request JSON-Schema/regex
  constraints; each batch request tracks its own `GuidedState`.
- `docs/GPU_HARDWARE_LIMITS.md`: measured decode bandwidth ceiling, prefill
  throughput, thermal/power/clock limits, and llama.cpp parity comparison.
- Full CUDA inference path: `GpuInferenceEngine` runs the entire dense GGUF
  transformer on NVIDIA GPUs (f16 weights, matvec, norms, RoPE, KV cache,
  attention, SwiGLU, head) with `--gpu-inference`.
- Multi-architecture CUDA fatbin (`cxx/cuda`) with native cubins for every
  CUDA 12.9 GPU plus a `compute_50` PTX fallback; opt-in `cuda-fatbin` feature.
- Repository foundation: security policy, contribution guide, API /
  architecture / semver documentation, container and Kubernetes deployment
  manifests, systemd unit, installer scripts, and release automation.
- Real-model validation harness `nve feature-check` (33 end-to-end checks) and
  CPU benchmark `nve bench`, plus `nve overlap` for async prefill/decode.
- Guided decoding CLI flags (`--guided-json`, `--guided-json-file`,
  `--guided-regex`) and engine API wiring.
- Async priority CPU scheduler: `submit()` returns a batch handle; decode work
  uses the urgent lane and prefill the normal lane.
- NumPy/llama.cpp reference-oracle scripts under `scripts/` and
  `docs/BENCHMARK.md` with measurements and memory-bandwidth analysis.

### Fixed

- Device RoPE rotated only head 0 on CUDA/HIP/Metal/oneAPI: pair count now
  covers all heads and the frequency index wraps within each head. Added
  Qwen3 half-split RoPE to `ComputeBackend` with a verified host fallback.
- Clamped `len` in CUDA/ROCm `rms_norm_f32` device paths to the buffer sizes.
- `paged_attention_f32` is now part of `ComputeBackend` and `GpuAttentionBridge`
  selects backends via the registry instead of hardcoding CUDA device 0.
- Qwen3 real-model inference: GQA head mapping (`h / kv_mul`, not `h % n_kv`),
  per-head Q/K RMSNorm, half-split RoPE applied to every head, GGUF batched
  weight layout, byte-level tokenizer, tied-embedding fallback.
- `linear_batch` used a transposed weight layout, corrupting `decode_batch`
  and speculative decoding; speculative output now matches greedy.
- Qwen3 chat template: emit the `enable_thinking=False` `<think>` segment so
  chat endpoints answer directly instead of stopping on a special token.
- `embed()` cloned the whole ~622 MB dequantized embedding table per token;
  cached rows cut decode latency several-fold.
- Guided mask validated raw GGUF symbols while `advance` used decoded text;
  both now use a decoded vocab, whitespace tokens are rejected for JSON, and
  an all-masked step fails open instead of silently returning token 0.
- Guided state was shared across all requests in a batch, so one request's
  schema corrupted another's; constraints are now per-request throughout
  `BatchEngine` (including `decode_batch` via `DecodeItem.guided`).
- Two-channel CPU scheduler deadlock: workers slept on the wrong lane when
  urgent work arrived later; replaced with a single channel that always wakes
  a worker, draining pending jobs by priority.

### Changed

- CUDA is now the validated full-device accelerator path; ROCm/Metal/oneAPI/ASIC
  backends are retained for when that hardware is wired up. Fixed stale `cfg`
  library-name functions that broke Linux builds.
- Prefill now uses the batched GEMM path; GEMM rewritten with L2-friendly loop
  order and fused 4/8-output AVX2 kernels (~15 → 142 GMAC/s).
- f16 weight cache with AVX2/F16C matvec for all quant formats (IQ4_NL included).
- Fixed matvec worker count at 3 on the target 6-core host for best TTFT.

## [1.0.0] - 2026-11-19

Initial production release of the Novium Virtualization Engine. The entire
history for this release consists of GPG-signed commits by `@Invarisum`.

### Added

- **Virtualization fabric & orchestration:** device mesh across x86 / ARM /
  RISC-V / GPU / NPU / custom ASIC; memory-bandwidth QoS; DMA, RDMA/TCP
  transport and collectives; paged KV-cache with copy-on-write prefix sharing;
  huge-page / NUMA / IOMMU abstractions; dynamic phase slicing with a
  zero-application-rewrite contract.
- **GGUF inference engine:** GGUF v2/v3 with all standard quant formats, a real
  BPE tokenizer, multi-architecture metadata, full transformer prefill/decode,
  sampling (temperature, top-k/top-p/min-p, penalties, stop strings, logprobs),
  continuous batching with chunked prefill, and tiered layer serving.
- **Device Fusion:** unified `novium-fused0` virtual device with role-based
  placement (prefill, decode, attention, expert, offload), multi-link physical
  transport profiles, and a weight router (ComputeLocal / FetchRemote /
  ShardAcross / StageInRam / Replicate / OffloadToDisk).
- **Parallelism & scheduling:** tensor / pipeline / data / expert / context
  parallelism in one planner; all-to-all collectives; expert-parallel MoE
  routing; prefill/decode overlap; out-of-order multi-step scheduling with
  dependency gating; priority queues, preemption and cancellation.
- **Memory & performance:** GPU KV pool, Q8_0 KV cache, lazy KV blocks, SSD/RAM
  virtual memory with LRU spill, async swap manager, fused RMSNorm/RoPE/SiLU
  kernels, AVX2/FMA dequantize-and-accumulate matvec, tiled FlashAttention,
  sparse / FP8 / MXFP4 DeepGEMM-style kernels, and bounded min-heap top-k
  sampling.
- **Attention & decoding:** MLA, MHA/GQA, CSA/CSA2 sparse attention,
  sliding-window / hybrid patterns, variable-length FlashAttention,
  speculative decoding with adaptive gamma, beam search, guided JSON-schema /
  regex decoding, and multi-LoRA adapters.
- **Serving API:** OpenAI-compatible `/v1/models`, `/v1/completions`,
  `/v1/chat/completions`, and `/v1/embeddings`; Anthropic-style `/v1/messages`;
  Cohere-style `/v1/rerank`; WebSocket streaming (`/ws`); binary `NVP1`
  protocol; SSE streaming; `/health`, `/ready`, `/build`, `/metrics`; typed
  error envelopes with request IDs; body/token limits, rate limiting, and
  graceful shutdown.
- **NVE-only features:** shared context fabric (fork/merge/pub-sub of named KV
  contexts), deterministic replay manifests, slice compiler with autotuning
  hints, and live thermal migration.
- **Bare-metal / WASM:** `novium-nano`, a `no_std` allocation-free fixed-shape
  GGUF inference engine with a flat-memory WASM API, plus `novium-nano-host`
  CLI.
- **Edge & tooling:** `EdgeProfile` / `EdgeTier` budgets, embedded git build
  provenance, `nve` CLI (`mesh`, `run`, `generate`, `serve`, `fuse`, `compile`,
  `info`), `nve-gguf inspect|quantize|validate`, Python bindings, and a
  hardware-agnostic CI pipeline (fmt / clippy / Linux / Windows / macOS).

### Signed commits included in this release

All commits below are GPG-signed (`git log --show-signature`).

- `a66fe74` Initial commit: NVE inference engine and serving stack
- `1226609` Add parity features: guided decoding, LoRA, scheduler policies, PD split, thermal placement, API extras
- `e69ab39` Add device kernels and in-graph distributed tensor parallel collectives
- `03e4dbb` Add iGPU support, cross-node pipelines, and paged attention kernel
- `62daec8` Finish device-native kernels and add GPU paged-attention bridge
- `f6da95f` Add MLA/hybrid attention, CSA, expert parallel, adaptive speculation, FP8/MX GEMMs, and router
- `832dbc3` Add NVE-only features: shared context fabric, replay manifests, slice compiler, thermal migration
- `a2beb0e` Add edge profiles, git build provenance, and production HTTP hardening
- `4784607` Add no_std bare-metal/WASM nano inference backend
- `adcd0f4` Optimize memory and latency across decode, KV, sampler, and nano
- `5140ddc` Clean repository, strengthen gitignore, and describe features generically
- `77f928f` Fix CI: host-neutral toolchain, rustfmt, and clippy correctness gate
- `e2b2b85` Close non-kernel gaps: model registry, GGUF tooling, API parity, beam/SWA, cross-rank MoE
- `d800bc3` Add prefill/decode overlap scheduling and graph fusion
- `00b30a4` Add Device Fusion: unified heterogeneous virtual device with role-based placement
- `a9391c2` Add multi-link transport and weight router to Device Fusion
- `954385f` Broaden architectures, multimodal, memory tiering, parallelism, batching, and serving

[Unreleased]: https://github.com/Invarisum/novium-virtualization-engine/compare/v1.1...HEAD
[1.1]: https://github.com/Invarisum/novium-virtualization-engine/compare/v1.0.0...v1.1
[1.0.0]: https://github.com/Invarisum/novium-virtualization-engine/releases/tag/v1.0.0
