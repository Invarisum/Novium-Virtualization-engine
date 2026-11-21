# Architecture

This document describes the internal structure of the Novium Virtualization
Engine (NVE): the crate map, the lifecycle of an inference request, and the
mechanisms behind Device Fusion, memory tiering, parallelism, scheduling, and
the security boundary.

## Crate Map

NVE is a Cargo workspace sharing version `0.1.0`, edition 2021, resolver 2,
and the Apache-2.0 license. Crates fall into layers:

### Virtualization core

| Crate | Responsibility |
| ----- | -------------- |
| `novium-virt-core` | `DeviceMesh`, `MemoryFabric` (bandwidth QoS), workload IR (`Workload`, `PhaseSpec`), edge profiles |
| `novium-virt-kernel` | Kernel memory management (huge pages, NUMA pinning, IOMMU/DMA-buf), PCIe BAR/MSI-X abstraction |
| `novium-virt-dma` | Async DMA descriptor rings and bandwidth governor (safe Rust over the C++ shim) |
| `novium-virt-rdma` | RDMA verbs abstraction with TCP fallback; NCCL-style collectives |
| `novium-virt-kvcache` | Paged attention block pool, copy-on-write sharing, per-layer block tables, zero-copy migration |
| `novium-virt-gpu` | CUDA / ROCm / Metal / oneAPI / ASIC backend registry with host fallbacks |
| `novium-virt-execution` | Layer partitioning and CPU tensor-parallel shards |
| `novium-virt-kernels` | AVX2/AVX-512 quant GEMM, FlashAttention, fused norm/RoPE/SiLU, async priority CPU scheduler |
| `novium-virt-compress` | Compressed weight store |
| `novium-virt-runtime` | Auto-slicer (prefill vs decode routing), emulator toggle, replay and live thermal migration |
| `novium-virt-build-info` | Build-time git provenance (SHA/branch/dirty/timestamp) |
| `novium-virt-cli` | The `nve` CLI: `mesh`, `run`, `generate`, `serve`, `fuse`, `compile`, `info`, `bench`, `feature-check`, `overlap` |

### Inference and serving

| Crate | Responsibility |
| ----- | -------------- |
| `novium-virt-llm` | GGUF loader, BPE tokenizer, transformer, sampling, batching, tiering, guided decoding, LoRA |
| `novium-virt-serve` | HTTP/1.1 API, SSE/WebSocket/NVP1 streaming, metrics, limits, rate limiting, auth, health |
| `novium-virt-router` | Load balancer (round-robin, least-inflight, power-of-two, consistent hash, weighted) with health tracking |
| `novium-model-registry` | Maps model families to GGUF config keys and tensor names |
| `novium-gguf-tools` | `nve-gguf inspect\|quantize\|validate` |
| `novium-multimodal` | Vision/audio → token embedding fusion |
| `novium-errors` | Shared error types |

### NVE-specific and edge

| Crate | Responsibility |
| ----- | -------------- |
| `novium-device-fusion` | Unified heterogeneous virtual device with role-based placement and weight routing |
| `novium-transport` | Physical link profiles (Ethernet, USB-C, USB, Thunderbolt, Wi-Fi, QSFP, RDMA, loopback) |
| `novium-context-fabric` | Named, forkable/mergeable KV contexts with pub/sub across processes and machines |
| `novium-slice-compiler` | Compiles workload TOML into a costed, shard-aware execution DAG |
| `novium-parallel` | Unified TP/PP/DP/EP/CP planner |
| `novium-swap` | Async swap manager with CPU offload tiering |
| `novium-nano` / `novium-nano-host` | `no_std`, allocation-free fixed-shape GGUF engine for MCUs/WASM and its std host |
| `novium-fuzz` | Fuzz targets |

### Native and bindings

- `cxx/` — C++17 DMA ring and KV-cache FFI shims; `include/novium_virt.h` is the
  stable C ABI shared by C++, Rust, and Python.
- `python/novium_virt/` — Python bindings (ctypes over the C ABI).

## Request Lifecycle

For a `POST /v1/chat/completions` request:

1. **Admission.** `novium-virt-serve` accepts the TCP connection subject to
   `max_connections`, reads headers (≤ 64 KiB) and body (≤ 1 MiB) with
   per-read timeouts, and stamps an `X-Request-Id`.
2. **Authorization & rate limit.** When enabled, `AuthConfig::authorize`
   checks `x-api-key` in constant time; POST endpoints pass through the
   token-bucket rate limiter (`429` on exhaustion).
3. **Validation.** The JSON body is deserialized, `messages` is checked for
   emptiness, the prompt is assembled (including tool definitions), and
   token / batch limits are enforced (`400` with a typed error envelope).
4. **Scheduling.** `BatchEngine` enqueues the request. `plan_iteration`
   allocates each tick to decode micro-batches first, then adaptive prefill
   chunks, so decode always gets a slot. Chunked prefill, priority queues,
   deadlines, preemption/resume, and goodput stats live here.
5. **Placement.** The runtime profiles devices and slices phases — prefill
   typically to the highest-FLOPS GPU cluster, decode to the lowest-latency
   NPU/edge device. Device Fusion (below) can present the whole mesh as one
   virtual device and assign roles by policy.
6. **Execution.** `novium-virt-llm` runs the transformer: fused RMSNorm/RoPE,
   paged attention over `novium-virt-kvcache` blocks, SwiGLU, and quantized
   GEMMs. Guided decoding masks are applied before softmax; LoRA adapters,
   speculative drafts, and expert-parallel routing are applied as configured.
7. **Streaming.** Events flow back through an unbounded channel. With
   `stream: false` they are collected into a single JSON response; with
   `stream: true` they are written as SSE chunks ending in `data: [DONE]`.
   WebSocket and NVP1 clients receive equivalent event frames.
8. **Observability & shutdown.** Request, error, token, latency and TTFT
   metrics are updated. `POST /shutdown` or `SIGTERM` flips readiness to `503`
   and drains in-flight work before exit.

## Device Fusion

`novium-device-fusion` exposes the entire heterogeneous mesh — CPU, iGPU,
dGPU, NPU, ASIC, MCU — as a single virtual device (`novium-fused0`). It is a
placement abstraction, **not** merely tensor parallelism:

- **Role assignment:** prefill, decode, attention, expert, and offload roles
  are chosen by policy — latency, throughput, power, memory, or thermal.
- **Budgeting:** shared-memory and offload budgets are computed from member
  specs; work is sharded when no single member fits. Tensor parallelism is one
  mechanism *inside* a fusion plan.
- **Physical links:** `novium-transport` supplies profiles for Ethernet,
  USB-C, USB, Thunderbolt, Wi-Fi, QSFP, RDMA and loopback, with framed TCP
  transfer for IP-capable links (`NVE_LINKS`).
- **Weight routing:** the router chooses ComputeLocal / FetchRemote /
  ShardAcross / StageInRam / Replicate / OffloadToDisk using member specs and
  measured link transfer time.

Inspect a plan with `nve fuse`, or use `Runtime::fuse_devices` /
`InferenceEngine::enable_device_fusion`.

## Memory Tiering

Memory is managed as a hierarchy, with hot data kept close to compute:

- **KV cache:** paged attention blocks with lazy allocation on first write,
  copy-on-write sharing, a prefix/prompt LRU cache, optional Q8_0 quantization
  (≈3.8× smaller), and zero-copy migration between devices.
- **Device memory:** `novium-virt-gpu` provides a GPU KV pool and lazy KV
  blocks; `novium-virt-kernel` abstracts huge pages, NUMA pinning and
  IOMMU/DMA-buf.
- **Host / SSD:** virtual memory spans SSD, RAM and device tiers with LRU
  spill; `novium-swap` performs async CPU offload. `--tiered` keeps only the
  GGUF header in RAM, fetches tensor bytes on demand, caches them under
  `--ram-cache-mb`, and prefetches the next layer while the current one runs.
- **Safety:** weight caches are dropped at layer boundaries so models larger
  than VRAM/RAM can be served layer-by-layer.

## Parallelism

`novium-parallel` unifies five axes in a single planner:

- **TP** tensor parallelism — column shards + all-reduce, row shards +
  all-gather (also available across nodes via `NVE_PEERS` / `NVE_RANK`).
- **PP** pipeline parallelism — cross-node layer pipelines.
- **DP** data parallelism — replicated shards with collective coordination.
- **EP** expert parallelism — sparse MoE dispatch/combine with top-k routing
  and an expert load balancer exchanging payloads across ranks.
- **CP** context parallelism — sequence sharding.

Collectives (`all_reduce`, `all_gather`, `broadcast`, `reduce_scatter`,
`barrier`) run over `novium-virt-rdma`, which uses RDMA verbs on IB/RoCE hosts
and a TCP fallback elsewhere. `novium-virt-compress` reduces weight payloads
on the wire.

## Scheduling

- **Continuous batching** with chunked prefill, iteration-level scheduling,
  static/micro/selective/speculative-assist/beam-parallel modes, and
  out-of-order multi-step execution with dependency gating.
- **Prefill/decode overlap:** decode micro-batches are allocated first each
  tick, then adaptive prefill chunks, so long prompts never starve decode.
- **Priority & deadlines:** priority queues, cancellation, KV-token budgets,
  preemption with resume, and `SchedulerStats` goodput reporting.
- **Determinism:** `SamplingParams::deterministic(seed)` gives reproducible
  greedy runs and ordered reductions; `runtime::replay` hashes every request,
  placement, KV mutation and sampled token for bit-exact regression runs.
- **Thermal awareness:** `ThermalPolicy` prefers cool, unthrottled devices
  using sysfs telemetry, and `runtime::migration` moves a running request off
  a hot device with hysteresis and rate limiting.
- **Async priority CPU scheduler:** `novium-virt-kernels::parallel` runs a fixed
  set of workers (3 by default) over a shared queue. `submit(priority, jobs)`
  returns a batch handle for non-blocking use; `parallel_run` waits. The engine
  tags decode kernels urgent (priority 1) and prefill kernels normal (0), so a
  decode request is served before queued prefill work when a worker frees up.
  Batch completion is an atomic counter. See `docs/BENCHMARK.md`.

## CPU Inference Hot Path

For dense GGUF models on CPU (validated on Qwen3-0.6B):

1. **Prefill** (`prefill_chunk`) projects all prompt tokens per layer with one
   GEMM (`matmul_f32_parallel`, L2-friendly loop order + fused 8-output AVX2
   kernel) and runs tiled causal attention; normal-priority lane.
2. **Decode** (`forward_transformer` per token) projects through an f16 weight
   cache with AVX2/F16C matvec; urgent-priority lane. The 151936-way output head
   is sharded across workers with a packed dequant-dot kernel.
3. **KV cache** is paged (8 tokens/block) with copy-on-write prefix sharing.

Embedding rows are materialized once at engine construction; `tensor_f32()`
would otherwise clone the whole dequantized table on every token. Output
logits match llama.cpp b12359 across all four quant formats. Full measurements,
the memory-bandwidth analysis (head ~25 GB/s, layers ~7 GB/s), and the
structural experiments are in `docs/BENCHMARK.md`.

## Security Boundary

- **Process boundary:** the HTTP server runs as a dedicated service. Container
  and systemd units run it as a non-root user with a read-only root filesystem,
  dropped capabilities, `NoNewPrivileges`, `PrivateTmp`, and resource limits.
- **Network boundary:** authentication is opt-in via `x-api-key` (constant-time
  comparison, fail-closed); opt-in per-client rate limiting and a connection
  cap bound exposure; TLS is expected at a reverse proxy or service mesh.
- **Request boundary:** hard caps on body size, header size, prompt tokens,
  max tokens, and batch size; read/write timeouts; typed error envelopes that
  never leak internal paths or stack traces.
- **Native boundary:** all `cxx/` FFI and device backends are wrapped in safe
  Rust; every backend has a verified host fallback so a failed JIT or launch
  never silently produces wrong results. `GpuInferenceEngine` is stricter: it
  reports device errors instead of falling back mid-forward.

## Full CUDA Inference Path

`novium-virt-llm::engine::gpu_inference::GpuInferenceEngine` reuses the GGUF
loader and tokenizer but runs the entire dense transformer on an NVIDIA GPU:
f16 weights resident in VRAM, `matvec_f16_f32` projections, device RMSNorm,
per-head Q/K norm, half-split RoPE, a contiguous device KV cache indexed by an
identity page table, the paged-attention kernel, SiLU-mul, residual adds and
the output head. Only the logits vector crosses back to the host for sampling.
Selected with `nve generate --gpu-inference`; dense, non-MLA, non-sparse models
only. The default path remains CPU execution with optional `--gpu-attention`.
- **Data boundary:** model files and KV contexts are process-local unless
  explicitly shared through the context fabric; replay manifests let operators
  verify deterministic behavior without exposing weights.
