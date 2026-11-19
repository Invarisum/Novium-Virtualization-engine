# Changelog

All notable changes to the Novium Virtualization Engine (NVE) are documented
in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](docs/SEMVER.md).

## [Unreleased]

### Added

- Repository foundation: security policy, contribution guide, API /
  architecture / semver documentation, container and Kubernetes deployment
  manifests, systemd unit, installer scripts, and release automation.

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

[Unreleased]: https://github.com/Invarisum/novium-virtualization-engine/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/Invarisum/novium-virtualization-engine/releases/tag/v1.0.0
