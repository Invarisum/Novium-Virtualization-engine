# Novium Virtualization Engine (NVE)

Heterogeneous virtualization fabric that pools **x86 / ARM / RISC-V / GPU / NPU / Custom ASIC**
hardware into one virtual device mesh, then **dynamically slices AI workloads** across it —
e.g. LLM **prefill → GPU cluster**, **decode/token-gen → edge NPU** — with **zero application rewrites**.

## Tech stack

| Layer | Tech |
|---|---|
| Orchestration / control plane | **Rust** (`crates/`) — device mesh, scheduler, memory-bandwidth QoS |
| Hot-path DMA / PCIe / kernels | **CUDA 12.9** (`cxx/cuda/`) + **C++17** (`cxx/`, `include/`) — native cubins for every NVIDIA GPU, zero-copy rings, FFI shim |
| Kernel memory mgmt | `novium-virt-kernel` — huge-pages, NUMA pinning, IOMMU/DMA-buf abstraction (Linux `hugetlbfs`/`dma-buf`, Windows locked-pages fallback) |
| DMA transfers | `novium-virt-dma` + `cxx/nve_dma.cc` — async descriptor rings, bandwidth governor |
| Fabric / scale-out | `novium-virt-rdma` — RDMA verbs abstraction w/ TCP fallback so it runs everywhere today, verbs on IB/RoCE hosts |
| PCIe drivers | `novium-virt-kernel::pcie` — BAR enumeration, MSI-X affinity, link-speed query (lspci/sysfs on Linux, stub on Windows) |
| KV-cache engine | `novium-virt-kvcache` — paged attention block pool, copy-on-write sharing, per-layer block tables, zero-copy migration |

## Layout

```
Novium Virtualization engine/
  Cargo.toml                  # workspace
  include/novium_virt.h       # stable C ABI shared by C++/Rust/Python
  cxx/nve_dma.cc              # C++ DMA ring + bandwidth shaper (FFI)
  cxx/nve_kvcache.cc          # C++ KV-cache block pool FFI shim
  cxx/cuda/fused_kernels.cu  # fused inference kernels (all NVIDIA architectures)
  cxx/cuda/Makefile           # CUDA 12.9 multi-arch fatbin build
  cxx/CMakeLists.txt
  crates/novium-virt-core/    # DeviceMesh, MemoryFabric (bandwidth QoS), Workload IR
  crates/novium-virt-dma/     # DMA engine (safe Rust over C++ ring)
  crates/novium-virt-rdma/    # RDMA/TCP transport + NCCL-style collectives
  crates/novium-virt-kernel/  # kernel mem mgmt + PCIe driver abstraction
  crates/novium-virt-kvcache/ # paged KV-cache: CoW sharing, prefix cache, Q8_0 mode
  crates/novium-virt-kernels/ # AVX2/AVX-512 quant GEMM, FlashAttention, fused norm/RoPE/SiLU
  crates/novium-virt-gpu/     # CUDA/ROCm/Metal/oneAPI/ASIC registry + host fallback
  crates/novium-virt-execution/ # layer partitioning + CPU tensor-parallel shards
  crates/novium-virt-llm/     # GGUF loader, BPE tokenizer, transformer, batching, tiering
  crates/novium-virt-serve/   # HTTP chat/completions API + SSE streaming
  crates/novium-virt-runtime/ # auto-slicer: prefill vs decode routing, no-rewrite API
  crates/novium-virt-cli/     # `nve` CLI: mesh, generate, serve, bench, feature-check, overlap
  python/novium_virt/         # Python bindings (ctypes over C ABI)
  examples/                   # prefill_on_gpu_decode_on_npu, llm_slice_toml
```

See [docs/FEATURES.md](docs/FEATURES.md) for the authoritative feature inventory
and a comparison matrix against vLLM, SGLang, DeepInfer, llama.cpp and Aphrodite.

## Quick start

```powershell
cd "C:\Users\uchih\Novium software stack\Novium Virtualization engine"
cargo run -p novium-virt-cli -- mesh
cargo run -p novium-virt-cli -- run
python python/demo_slice.py

# tests (MinGW dlltool is required on this Windows toolchain)
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cargo test --workspace
```

### Linux / NVIDIA setup

Linux is a first-class target. On Ubuntu/Debian:

```bash
sudo apt install build-essential cmake pkg-config libssl-dev
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal

# The NVIDIA driver must be installed and the UVM module loaded. CUDA init
# fails with error 999 when /dev/nvidia-uvm exists but has no backing driver.
sudo modprobe nvidia-uvm
test -c /dev/nvidia-uvm

cargo build --workspace
cargo test --workspace
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader

# Full-device inference on the GPU (CPU path is the default without the flag):
cargo run -p novium-virt-cli -- generate --model Qwen3-0.6B-IQ4_NL.gguf \
  --prompt "The capital of France is" --max-tokens 8 --temperature 0 --gpu-inference
```

Optional native cubins (needs the CUDA 12.9 toolkit):

```bash
make -C cxx/cuda NVCC=/usr/local/cuda-12.9/bin/nvcc
cargo build -p novium-virt-gpu --features cuda-fatbin
```

Without a CUDA toolkit the embedded `sm_50` PTX is JIT-ed by the driver at
runtime, so no build-time GPU dependency exists.

Validated on Linux with a GTX 960M (CC 5.0, driver 580): all embedded PTX
kernels pass on-device checks, and the Qwen3-0.6B IQ4_NL, Q5_K_S and BF16 GGUFs
all generate the same greedy prefix on the GPU (`Paris. The capital of ...`).
Prefill expands GPU-resident f16 weights one matrix at a time into a reusable
~12.6 MB f32 scratch and uses cuBLAS FP32 SGEMM (`NVE_PREFILL_GEMM=custom`
restores the pure custom path); batched RoPE and causal attention are one launch
per layer. A 105-token prefill is ~521 tok/s.

Decode uses **original `vecopt` kernels** (`cxx/cuda/vecopt.cu`) written from the
requirements in `REVERSE_ENGINEERING.md`, not ported source: IQ4_NL body weights
are repacked once at load into fp16 block scales + int8 codebook values (register
PRMT lookup, no `__constant__` traffic), the tied Q6K head stays quantized in a
planar int8 layout, and QKV / gate-up plus SwiGLU are fused into single launches.
An 8-warp attention variant handles longer contexts and `--gpu-spec` verifies a
window of drafted tokens in one batched pass. Device argmax avoids the 608 KB
logit copy per token. Measured steady-state decode is **~80 tok/s** at 1.2 GHz,
~1.27× llama.cpp CUDA on the same model. `crates/novium-virt-llm/examples/gpu_debug.rs`
prints GPU top-5 logits for parity checks. Full numbers, hardware limits and
reproduction commands are in [docs/BENCHMARK.md](docs/BENCHMARK.md) and
[docs/GPU_HARDWARE_LIMITS.md](docs/GPU_HARDWARE_LIMITS.md).

## LLM inference and HTTP serving

The `novium-virt-llm` crate is a working GGUF inference engine; `novium-virt-serve`
exposes it over HTTP. Features:

- GGUF v2/v3 with all standard quant formats dequantized (Q4/Q5/Q8/K-quants/IQ),
  f16/bf16 support, multi-architecture metadata (llama, mistral, qwen2/3, gemma,
  phi, mixtral, starcoder2).
- Real BPE tokenizer from GGUF metadata (merges, scores, byte fallback, specials).
- Full transformer forward (RMSNorm, RoPE, GQA paged attention, SwiGLU) with
  **real prefill** and KV-cache filling; batched decode with AVX2-accelerated
  GEMMs via `novium-virt-kernels`.
- Sampling: temperature, top-k, top-p, min-p, typical-p, repetition/frequency/
  presence penalties, bad words, seed, logprobs, stop strings.
- Continuous batching scheduler with chunked prefill, streaming SSE and
  prefix-cache-aware LRU KV eviction.
- Guided decoding: JSON-Schema- and regex-constrained sampling via
  `--guided-json`, `--guided-json-file`, `--guided-regex` on `nve generate`.
- Async CPU scheduler with urgent (decode) and normal (prefill) lanes: a decode
  request is never starved by a long prefill. See [docs/BENCHMARK.md](docs/BENCHMARK.md).

```powershell
# one-shot generation
cargo run -p novium-virt-cli -- generate --model model.gguf --prompt "Hello" --max-tokens 64

# HTTP API on :8080 (chat/completions, completions, models, health, metrics)
cargo run -p novium-virt-cli -- serve --model model.gguf --addr 127.0.0.1:8080 --max-batch 32

curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" `
  -d '{"model":"model.gguf","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'

# guided decoding (JSON schema / regex)
nve generate --model model.gguf --guided-json-file schema.json --prompt "Return a record"

# CPU throughput / latency benchmark and real-model feature audit
nve bench --model model.gguf --prefill-tokens 128 --decode-tokens 32 --runs 3 --compare
nve feature-check --model model.gguf          # 36 end-to-end checks
nve overlap --model model.gguf --prefill-tokens 256 --decode-tokens 8
```

### CPU performance and validation

On Qwen3-0.6B GGUFs the CPU path reaches ~110+ tok/s prefill and ~13 tok/s
decode (idle host). Decode parity with llama.cpp is exact on tested prompts, but
throughput is below the llama.cpp reference (~31.7 t/s on this box); the isolated
dot A/B harness and the honest gap analysis are in [docs/BENCHMARK.md](docs/BENCHMARK.md)
and [docs/SPEED_ROADMAP.md](docs/SPEED_ROADMAP.md).

`nve feature-check` exercises every feature against a real model: sampling,
guided decoding, LoRA, fusion, KV quantization, tensor parallelism, tiered
loading, speculative decoding, continuous batching, prefix cache, context fabric
fork/pub-sub, PD disaggregation, cluster collectives, cross-rank MoE, pipeline,
guided HTTP `response_format`, extended samplers (DRY/XTC/Mirostat/Top-A/
dynamic-temp), EBNF grammars, jump-forward, replay, and the async priority
lanes. All 36 checks pass on IQ4_NL.

Reference logits from llama.cpp b12359 are taken as ground truth; all four
Qwen3-0.6B quant formats match after the GQA/RoPE fixes (cosine 0.9986–0.99999).

## Virtual accelerator (Novium Emulator) — runtime toggle

The Novium Emulator can be registered in the mesh as a virtual accelerator
(`novium-emu0`, `CustomAsic`). When the toggle is on, **all emulation** — every
phase of every workload — is dispatched to the emulator through its C ABI
(`aism_*`), and slices carry real cycle counts (`emu_cycles`) instead of the
purely analytical model. Toggle off restores the normal mesh.

```powershell
# on/off per run
nve run --virtual-accelerator          # or --no-virtual-accelerator
nve mesh --virtual-accelerator         # mesh lists novium-emu0

# env-var switch
$env:NVE_VIRTUAL_ACCELERATOR = "1"
$env:NVE_EMU_LIB = "<stack>\Novium Emulator\build-dbg\libaism_emulator.dll"
nve run

# programmatic (Rust)
rt.set_virtual_accelerator(true)?;     // Runtime API, instant, no rebuild
rt.set_virtual_accelerator(false)?;    // removes novium-emu0, restores mesh
```

`NVE_EMU_LIB` points at a shared library exporting the aism_* C ABI
(both `build\libaism_emulator.dll` and `build-dbg\libaism_emulator.dll` now do;
the emulator repo ships `aism_exports.def` because MinGW ignores
WINDOWS_EXPORT_ALL_SYMBOLS there). The DLL needs MinGW runtime DLLs on
`PATH` (e.g. `C:\msys64\ucrt64\bin`). Hot path notes:
the bridge creates the emulator with a 64 KB footprint (not the 64 MB
defaults) and prefers the emulator's `aism_reset_light` over the 128 MB
`aism_reset` when available, so toggling the accelerator costs ~2-3 ms per
run on top of the normal mesh.

Python: `plan(wl, virtual_accelerator=True)` or `NVE_VIRTUAL_ACCELERATOR=1`.

## Inference status

Shipped: GGUF v2/v3 + all quant dequantizers, real BPE tokenizer, multi-arch
config metadata, full transformer prefill/decode, paged KV with prefix cache,
continuous batching with chunked prefill and streaming, full sampler,
HTTP chat/completions API, metrics, and an end-to-end synthetic-GGUF test.

### Tiered layer serving (AirLLM-style)

`--tiered` keeps only the GGUF header in RAM; tensor bytes are fetched from SSD
on demand, LRU-cached in system RAM under `--ram-cache-mb`, and the next layer is
prefetched while the current one runs. Weight caches are dropped at every layer
boundary, so a model much larger than VRAM/RAM can be served layer-by-layer.

```powershell
cargo run -p novium-virt-cli -- generate --model big.gguf --tiered --ram-cache-mb 2048 --prompt "Hi"
cargo run -p novium-virt-cli -- serve --model big.gguf --tiered --ram-cache-mb 4096
```

### Parity features

- **Scheduler**: priority queues (`Priority`), deadline/cancel support, KV-token
  budgets, preemption with resume, goodput stats (`SchedulerStats`).
- **Guided decoding**: JSON-schema and regex-constrained token masks
  (`sampling::guided`), applied before softmax in every decode path.
- **Multi-LoRA**: named adapters with rank/alpha via `engine::lora::LoraRegistry`
  and `InferenceEngine::set_lora_adapter`.
- **API**: `/v1/embeddings`, tool/function-call fields, latency + TTFT histograms,
  typed error envelopes.
- **PD disaggregation**: `engine::disaggregated::DisaggregatedEngine` runs prefill
  on one engine, ships KV blocks over TCP/RDMA, and decodes on another;
  `local_transfer()` covers the single-host case.
- **Thermal-aware placement**: `ThermalPolicy` + `best_for_thermal()` prefer cool,
  unthrottled devices using sysfs telemetry on Linux.
- **Deterministic mode**: `SamplingParams::deterministic(seed)` for reproducible
  greedy runs and ordered reductions.

### Breadth: models, memory, parallelism, serving

- 69 architecture families in the registry (MoE, vision, audio, Mamba/RWKV,
  encoder-decoder, diffusion), ternary/BitNet quantization and zero-skipping
  ternary matvec; multimodal vision/audio→token embedding fusion.
- All quant families: Q4/Q5/Q8, K-quants, IQ, MXFP4/NVFP4, FP8, TQ1/TQ2.
- Memory: GPU KV pool, lazy KV blocks, Q8_0 KV, SSD/RAM/device virtual memory
  with LRU spill, async swap manager with CPU offload tiering, prefix/prompt cache.
- Parallelism: TP/PP/DP/EP/CP in one planner, all-to-all collective, expert-parallel
  load balancer, expert-parallel MoE routing across ranks.
- Batching: static, continuous, chunked-prefill, iteration-level, selective,
  micro-batch, speculative-assist, beam-parallel, plus out-of-order multi-step
  scheduling with dependency gating.
- Serving: HTTP chat/completions/embeddings/messages/rerank, WebSocket streaming,
  binary `NVP1` protocol, structured health endpoints.
- Kernel fusion, batch invariance helpers, grammar/JSON/regex guided decoding.

### Device Fusion (not just tensor parallelism)

`novium-device-fusion` presents the whole heterogeneous mesh — CPU, iGPU,
dGPU, NPU, ASIC, MCU — as ONE virtual device (`novium-fused0`). It assigns
prefill, decode, attention, expert and offload roles by policy (latency,
throughput, power, memory, thermal), computes shared-memory/offload budgets,
and can shard work when no single member fits. Tensor parallelism is one
mechanism *inside* a fusion plan, not the feature itself. Use `nve fuse` to
inspect the plan, or `Runtime::fuse_devices` / `InferenceEngine::enable_device_fusion`.

`novium-transport` supplies the physical links underneath fusion: Ethernet,
USB-C, USB, Thunderbolt, Wi-Fi, QSFP, RDMA and loopback profiles, with framed
TCP transfer for IP-capable links (`NVE_LINKS=ethernet=host:port,10,50;...`).
The weight router inside Device Fusion chooses ComputeLocal / FetchRemote /
ShardAcross / StageInRam / Replicate / OffloadToDisk using member specs and
link transfer time — `nve fuse` prints both the link list and weight routes.

### Custom scheduling and fusion

- **Prefill/decode overlap**: `plan_iteration` allocates each tick to decode
  micro-batches first, then adaptive prefill chunks, so decode always gets a
  slot — even a very small one — while long prompts are processed.
- **Dynamic fusion**: `engine::fusion` provides fused RMSNorm→projection and
  SwiGLU/no-intermediate paths; `--fusion` enables fused norm projections.

### Model coverage, tooling, and decoding

- `novium-model-registry` maps 27 model families (plus aliases) to
  architecture-specific GGUF config keys and tensor names; the engine resolves
  names through it with a llama-style fallback.
- `nve-gguf inspect|quantize|validate` inspects, requantizes (Q8_0/Q4_0/Q4_K/
  MXFP4) and validates GGUF files — `cargo run -p novium-gguf-tools -- ...`.
- Beam search (`InferenceEngine::generate_beam`) and parallel/gumbel sampling;
  sliding-window bounded KV replay with memory estimates.
- Serving API additions: `/v1/messages`, `/v1/rerank`, tool-call and reasoning
  extraction, richer model cards with build provenance.
- Sparse MoE expert parallelism now exchanges payloads/results across ranks via
  collectives instead of running rank-local only.

### Memory & latency optimizations

- No per-token weight copies in the decode hot path: packed weights are
  borrowed from the cache, and Q/K/V pages are gathered once per layer.
- Top-k/top-p sampling uses a bounded min-heap — O(V log k) instead of
  O(V log V) over 128k vocabularies, with bit-identical results.
- KV blocks are allocated lazily on first write and their buffers are reclaimed
  on free — a 4096×256 KiB pool now starts at ~0 bytes instead of 1 GiB.
- `novium-nano` adds optional Q8_0 KV (≈3.8× smaller), an 8-entry dequantized
  row cache, and reduced fixed scratch capacities.

### Bare-metal / WASM backend

`novium-nano` is a genuine `#![no_std]`, allocation-free fixed-shape GGUF
inference engine for MCUs and WebAssembly: GGUF v2/v3 parsing from a byte slice,
F32/F16/BF16/Q4_0/Q8_0 weights, libm-free math (rsqrt/exp/sin/cos), fixed KV
cache, and a greedy transformer decode loop. `novium-nano-host` provides std
file loading and the `nve-nano` CLI. The `wasm` feature exports a flat-memory
API (`nano_init`, `nano_infer`, `nano_reset`, `nano_kv_bytes`) over a 64/128/1/1/64/256/64 geometry.

```powershell
./scripts/build-nano-wasm.ps1   # or build-nano-wasm.sh on Linux/macOS
cargo run -p novium-nano-host -- model.gguf 32
```

### Edge and production readiness

- `EdgeProfile` / `EdgeTier` derive conservative KV, batch, thread, chunk and
  power budgets from device RAM/TFLOPS/bandwidth; `nve generate|serve --edge`
  applies them automatically.
- Git provenance is embedded at build time (`novium-virt-build-info`);
  `nve info` prints SHA/branch/dirty/timestamp, and `/build` exposes the same
  JSON from the server.
- Production HTTP hardening: body/token limits, 413/429 envelopes, read/write
  timeouts, connection caps, graceful shutdown (`/ready`, `/shutdown`),
  per-client rate limiting, request IDs and `X-Request-Id` headers.

### NVE-only features

- **Shared context fabric** (`novium-context-fabric`): named KV contexts that
  agents can fork (CoW), merge (byte-averaged), and publish/subscribe across
  processes and machines over RDMA/TCP.
- **Deterministic replay manifests** (`runtime::replay`): every request,
  placement, KV mutation and sampled token is hashed and recorded; a verifier
  reports the first divergence for bit-exact agent regression runs.
- **Slice compiler** (`novium-slice-compiler`, `nve compile --workload …`):
  compiles a plain workload TOML into a costed, shard-aware execution DAG with
  deadline/power policies and autotuning hints.
- **Live thermal migration** (`runtime::migration`): hysteresis + rate-limited
  plans that move a running request off a hot device before it throttles.

### Advanced attention, MoE, and decoding features

- **Attention**: MLA (latent KV + absorbed queries), explicit MHA/GQA, CSA and
  CSA2 sparse attention with block/token top-k selection, sliding-window and
  hybrid per-layer patterns, variable-length FlashAttention.
- **MoE**: sparse expert-parallel dispatch/combine (`engine::expert_parallel`)
  with top-k routing and rank-local expert execution.
- **Speculative**: adaptive γ with acceptance EMA and batched target verification.
- **Decode**: fused Q/K/V projection (`--fused-qkv`), in-place logit processor,
  EMA decode stats, early-stop helper.
- **GEMMs**: FP8 blockwise and MXFP4 DeepGEMM-style kernels with AVX2 dot loops,
  plus criterion benches (`cargo bench -p novium-virt-kernels --bench sparse_gemm`).
- **Serving**: `novium-virt-router` load balancer (round-robin, least-inflight,
  power-of-two, consistent hash, weighted) with health tracking.

### iGPU support

- `Arch::IntegratedGpu` plus `DeviceSpec::integrated()` model shared-memory
  devices; CUDA/ROCm/oneAPI backends prefer managed/SVM allocations for them,
  and `nve mesh` labels detected iGPUs.
  MLA metadata (`attention.*_lora_rank`, `qk_*_head_dim`, `nve.attention_pattern`)
  is parsed into `ModelConfig`; automatic MLA layer dispatch still requires
  model-specific GGUF tensor naming in the loader.

### Device kernels and distributed inference

- CUDA is the validated full-device path; ROCm/Metal/oneAPI/ASIC backends stay
  in the registry for when that hardware arrives. `GpuInferenceEngine` runs the whole
  dense GGUF transformer — RMSNorm, QKV projections, per-head Q/K norm, RoPE,
  paged KV cache, attention, SwiGLU, residual adds and the output head — on the
  device; f16 weights are uploaded once and every op stays resident in VRAM.
  The default build needs no toolkit: seven embedded `sm_50` PTX kernels are
  JIT-ed by the driver and run on every NVIDIA GPU (Maxwell through Blackwell).
  `nve generate --gpu-inference` selects the full device path; the CPU engine
  remains as a verified fallback.
- Tensor-parallel matmul runs collectives *inside* the graph: with `NVE_PEERS`
  and `NVE_RANK`, column shards are all-reduced and row shards all-gathered
  across nodes via `ClusterSession` / `ClusterConfig`.

### Performance & scale

- **Fast decode**: fused dequantize-and-accumulate matvec (Q4/Q5/Q8/K,
  F16/BF16, MXFP4/NVFP4/F8_E4M3) with AVX2+FMA — no full-tensor f32 expansion.
- **Fast prefill**: tiled FlashAttention with online softmax, plus fused
  RMSNorm / RoPE / SiLU-mul kernels.
- **Batching**: continuous batching, chunked prefill, Q8_0 quantized KV
  (`--kv-quant`), LRU prefix cache, SSE streaming.
- **Speculative decoding**: draft proposes γ tokens, target verifies in one
  pass and replays KV on rejection — `nve generate --draft draft.gguf`.
- **Tensor parallelism**: `--tensor-parallel N` shards projections across N CPU
  worker threads with row-sharding or column-sharding + all-reduce.
- **MoE offload**: experts are placed GPU-VRAM-first; overflow experts execute
  on CPU from system RAM via top-k SwiGLU routing.
- **Connectivity**: framed TCP/RDMA KV transfer (`NVE_PEERS`,
  `NVE_RDMA_ENDPOINT`) and NCCL-style collectives (`all_reduce`, `all_gather`,
  `broadcast`, `reduce_scatter`, `barrier`) for multi-node groups.

All identified CPU-side gaps are now implemented: CUDA PTX fused kernels and a
GPU-resident paged-attention kernel (opt in with `--gpu-attention`), ROCm HIP
kernels compiled via hiprtc, oneAPI kernels compiled via OpenCL CL source, and
Metal MSL kernels compiled through the Objective-C runtime. Every native path
falls back to verified host math on any failure. Cross-node layer pipelines and
a portable paged-attention kernel are also included. The validated accelerator
work additionally covers the full-device NVIDIA CUDA inference engine
(`--gpu-inference`), which runs the entire dense GGUF transformer on GPU.
The ROCm/Metal/oneAPI/ASIC backends remain wired into the registry with their
host fallbacks and can be enabled as that hardware arrives. Native cubins for
every CUDA 12.9 architecture are built by `make -C cxx/cuda`; the driver selects
the right one at runtime and falls back to embedded `sm_50` PTX (Maxwell /
GTX 960M). Hardware validation on ROCm/Metal/oneAPI devices is still
recommended; the test suite covers the fallbacks and kernel-source/marshalling
invariants on machines without GPUs.

CPU kernel tuning is covered by `nve bench` and `docs/BENCHMARK.md`;
real-model validation is covered by `nve feature-check` (36 checks on the
CPU-focused line, 33 on the CUDA validation host) and the llama.cpp reference
dumps under `llama-ref/` (gitignored). Still out of scope: GPU/NPU kernel tuning
and hardware validation for the new full-device path on ROCm/Metal/oneAPI
devices (the sandbox driver blocks `cuInit`, so only compile/PTX/CPU checks ran
there).

## The "no rewrite" contract

Developers submit a plain workload (TOML or Python `NveWorkload`) describing
phases (`prefill`, `decode`, ...). The runtime profiles each device
(FLOPS, VRAM, bandwidth, latency) and slices phases automatically:

```toml
[workload.llm-7b]
phases = ["prefill", "decode"]
[prefill]  affinity = "max_flops"     # -> x86/GPU cluster
[decode]   affinity = "min_latency"   # -> edge NPU
```

No per-device code paths in user code — the engine migrates KV-cache via
DMA/RDMA under the hood.
