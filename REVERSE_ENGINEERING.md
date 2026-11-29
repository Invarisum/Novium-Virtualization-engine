# REVERSE ENGINEERING THE INFERENCE STACK
## A full teardown of eight LLM inference engines — purpose, kernels, engines, and a blueprint to build your own

> Compiled from a line-level reading of the source trees in `C:\Users\uchih\rea`.
> Method: every claim below is tied to a file path. Where a claim comes from a repo's own docs rather than code, it is
> marked *(doc)*. Where it is this document's inference rather than the repo's statement, it is marked *(inference)*.

---

## TABLE OF CONTENTS

- **Part 0** — The collection at a glance: what each repo is, what it is *for*, and the taxonomy of the whole field
- **Part 1** — The physics: why every inference engine converges on the same shape (roofline, prefill vs decode, the memory wall)
- **Part 2** — **basalt**: the Blackwell specialist — NVFP4 tensor cores, expert tiering across VRAM/peer/RAM/file, speculative windows as the batching primitive
- **Part 3** — **DeepInfer**: the hyperscaler production framework — SM100 + Ascend, MTP/DSpark, batch-invariant kernels
- **Part 4** — **BitNet**: the 1.58-bit ternary edge stack
- **Part 5** — **Strata**: the multi-backend consumer engine (CUDA/HIP/SYCL/Metal)
- **Part 6** — **airllm**: the layer-streaming trick (70B on a laptop)
- **Part 7** — **vLLM**: the reference architecture — PagedAttention, V1 engine, continuous batching
- **Part 8** — **SGLang**: the reference scheduler — RadixAttention, overlap scheduling
- **Part 9** — **llama.cpp**: the general kernel library — ggml, every quant, every backend
- **Part 10** — Comparative kernel engineering: GEMV vs GEMM, attention kernels, quant formats, MoE dispatch, speculation — side by side
- **Part 10A** — vLLM & llama.cpp kernel deep dive: dispatch trees, MMVQ/dp4a, paged attention, fused MoE, Gumbel sampling, rejection verification
- **Part 10B** — IQ4_NL decode vec_dot root-cause playbook for a custom engine (divergent codebook trap, activation contract, batch dispatch, profiler checklist, sm_50 case study)
- **Part 11** — Comparative engine design: schedulers, KV caches, batching loops — side by side
- **Part 12** — **THE BLUEPRINT**: how to design and build your own engine from what these prove
- **Part 13** — Integration guide: the exact reuse surface of each repo, and how to combine them
- **Part 14** — The verification culture: parity tests, identity gates, benchmark hygiene
- **Appendix A** — File map of each tree
- **Appendix B** — Glossary

---

# PART 0 — THE COLLECTION AT A GLANCE

## 0.1 The inventory

| # | Repo | Language | Primary target | One-line identity | Kernel count (approx) |
|---|------|----------|----------------|-------------------|----------------------|
| 1 | `basalt` | C++20/CUDA | NVIDIA Blackwell sm_120 only, CUDA 13 | A hand-built local serving engine for five specific model families, tuned per-kernel to one GPU generation | ~150 .cu/.cuh |
| 2 | `DeepInfer` | Python/C++/CUDA + TileLang | NVIDIA SM100 (B200-class) + Ascend 950 | The open-sourced serving core of DeepSeek's production fleet (offline-inference slice) | kernel libs (FlashMLA, DeepGEMM, DeepEP) + TileLang |
| 3 | `BitNet` | Python/C++ | CPU (ARM/x86) + optional GPU | Microsoft's 1.58-bit ternary-weight inference (W1.58A8) | custom bitlinear GEMM backends |
| 4 | `Strata` | C++/CUDA/HIP/SYCL/Metal + Python + Tauri | Consumer GPUs: NVIDIA, AMD, Apple | A consumer desktop product: app + CLI + engine, one engine source tree, four GPU backends | engine tree `src/`, `metal/`, `sycl/` |
| 5 | `airllm` | Python | Any GPU, tiny VRAM | Run a 70B on 4 GB VRAM by streaming one transformer layer at a time | none (uses stock torch) |
| 6 | `vLLM` | Python/C++/CUDA/Triton | Datacenter NVIDIA (+ more) | The industry's reference serving stack: PagedAttention, continuous batching, V1 engine | Triton + CUDA + FlashInfer/FA |
| 7 | `SGLang` | Python/CUDA/Triton | Datacenter NVIDIA (+ more) | The other reference stack: RadixAttention prefix tree, zero-overhead overlap scheduler, EAGLE | FlashInfer + Triton + FlashMLA |
| 8 | `llama.cpp` | C/CUDA/Metal/… | Everything: CPU to phone to GPU | The universal kernel library: ggml graph runtime, every quantization format, every backend | hundreds, `ggml/src/ggml-cuda/` |

## 0.2 How they relate — the field's four design questions

Every engine in this collection is an answer to the same four questions. Reading them this way turns eight repos into
one lesson:

**Q1. Where do the weights live at the moment of the multiply?**
- *All in VRAM*: vLLM, SGLang, llama.cpp (GPU builds), basalt dense weights, BitNet (dequant-to-int8 on the fly).
- *VRAM + tiered overflow*: basalt (VRAM → peer card → page-locked RAM → file, adaptive tiers); Strata (offload packs); airllm (RAM/disk, one layer at a time — the extreme case).
- *Recomputed, never stored*: BitNet's ternary codes are so small that "storage" nearly disappears; airllm deliberately re-reads.

**Q2. Who computes a weight multiply, and with what instruction?**
- Dense tensor-core GEMM on FP8/BF16/INT8: DeepInfer (DeepGEMM), vLLM/SGLang (cuBLAS, CUTLASS, machete, marlin).
- Quantized tensor-core GEMM: basalt's NVFP4 MMQ path (`src/prefill/mmq/`, mma path), llama.cpp MMQ, Strata.
- Memory-bound GEMV (decode, batch = small): every engine has a separate kernel family; basalt `s_gemv`/`native_mmvq`, llama.cpp `mmvq`, vLLM's paged paths.
- CPU SIMD: basalt (AVX2/AVX-512/VNNI expert pool), llama.cpp (the original backend), BitNet (kleidiai/llamafile).

**Q3. What does the scheduler put in one pass?**
- One sequence at a time: airllm, basalt solo windows, BitNet.
- Continuous batching of independent sequences: vLLM, SGLang, llama.cpp server, DeepInfer.
- **Speculative-verify windows as the batching primitive**: basalt (a "window" of 1–8 rows = anchor + drafts; multi-slot batching is a union of segments) — this is basalt's defining idea.
- Chunked prefill mixed with decode: vLLM V1, SGLang, DeepInfer.

**Q4. What is the KV cache and who owns it?**
- Per-request contiguous: llama.cpp (one big cache per context), airllm.
- Paged blocks with a free list: vLLM (block tables), SGLang (paged pool), basalt qwen4exp (elastic KV arena carved out of the expert cache's tail).
- Prefix-shared trees: SGLang RadixAttention (radix tree over tokens), vLLM V1 (hash-chained prefix cache), basalt (conversation checkpoints + slot affinity + prompt matching).
- Compressed/latent: DeepInfer, basalt deepseek41 & hy4flash (MLA latent rows, compressed KV + compressor state).

## 0.3 What each repo is *actually for* (specialty)

- **basalt** — "I own a 5090 and one of five specific models; I want the fastest possible local server, and I accept
  that the engine knows each model individually." Its specialty is *vertical integration*: its own file format
  (`.basalt`), its own quant layouts (NVFP4 planes), its own expert tiering with GPU-side doorbells to CPU workers,
  its own speculative window machinery, and bitwise-identity test culture. No other repo in the collection does
  GPU↔CPU cooperative MoE this way.
- **DeepInfer** — "I run thousands of GPUs serving one model family; give me the kernels and the scheduler, I'll add
  KV cache and disaggregation myself." Its specialty is *scale patterns*: attention-DP / context-parallel, MoE EP with
  EPLB, draft-then-verify decoding (MTP/DSpark), SWA bounded replay, batch-invariant kernels and deterministic sampling.
- **BitNet** — "Weights are 1.58 bits and activations are int8; make a CPU sing." Its specialty is *the bit-packing
  frontier* — what happens when you redesign the model itself so inference kernels become integer dot products.
- **Strata** — "Ship an app that runs models on whatever GPU the user has." Its specialty is *backend breadth with
  one engine*: CUDA, HIP, SYCL, Metal from one C++ tree, plus a Tauri desktop shell and a `strata` CLI.
- **airllm** — "VRAM is the constraint; physics says I can trade time for memory." Its specialty is the *layer-streaming
  extreme*: keep activations + one layer resident, mmap the rest.
- **vLLM** — "The default answer for serving." Its specialty is *architecture as a product*: PagedAttention's block
  tables, V1's process model, chunked prefill, CUDA-graph decode, and a pluggable kernel/backends ecosystem.
- **SGLang** — "The default answer for agent workloads with shared prefixes." Its specialty is *prefix reuse as a
  first-class data structure* (RadixAttention) and a scheduler that overlaps CPU work with GPU compute.
- **llama.cpp** — "Any hardware, any model, no framework." Its specialty is *the tensor library*: ggml's compute
  graphs, a backend abstraction, and the world's most complete quantized-kernel collection.

## 0.4 The one-paragraph version of the whole document

Fast LLM inference is a memory-bandwidth problem dressed as a compute problem. Decode (one token at a time) reads the
whole model for every token, so it is bound by bytes/s: every engine therefore (a) shrinks the bytes (quantization),
(b) shrinks the reads (prefix reuse, KV paging, expert sparsity, speculation to amortize reads across accepted tokens),
and (c) overlaps the reads with anything else that must happen (PDL on Blackwell, async schedulers, doorbell-driven
CPU pools, CUDA graphs). Prefill (many tokens at once) is compute-bound, so engines flip to tensor-core GEMMs, chunk
long prompts so decode isn't starved, and share everything they can across tokens. Each repo in this collection is a
different point in that design space, and Part 12 assembles the points into one blueprint.

---


# PART 1 — THE PHYSICS: WHY EVERY ENGINE LOOKS LIKE THIS

This part is the mental model. Every design decision in every repo traces back to these six facts.

## 1.1 The two phases have opposite bottlenecks

**Prefill** (processing the prompt): all tokens of the prompt go through the model *together*. Every GEMM is
`[n_tokens × d] × [d × d]` — wide, dense, compute-heavy. On any modern GPU the tensor cores outrun the memory bus
for large `n_tokens`, so **prefill is compute-bound**. More tokens per pass = more FLOPs per byte fetched = higher
utilization.

**Decode** (generating one token at a time): each step is a *matrix–vector* product: `[1 × d] × [d × d]`. The GPU
reads every weight byte to produce one token's worth of FLOPs. Arithmetic intensity ≈ 2 FLOPs per byte. **Decode is
memory-bound**, and on a 5090 (≈1.8 TB/s) or B200 (≈8 TB/s HBM3e), *bytes*, not FLOPs, set the token rate.

Consequences, seen directly in the code:

| Consequence | Where it appears |
|---|---|
| Two separate kernel families for the same matmul | basalt: `s_gemv`/`native_mmvq` (decode) vs `src/prefill/mmq/` + `window_gemm` (prefill); llama.cpp: `mul_mat_vec_q` vs `mul_mat_q`; vLLM/SGLang: FlashAttention `decode` vs `varlen` (prefill) kernels |
| Quantization dominates decode speed | every repo's format zoo; basalt ships NVFP4 experts *because* 4-bit expert rows halve the decode read |
| Prefill wants big batches, decode wants small ones | chunked prefill everywhere; vLLM `max_num_batched_tokens` vs `max_num_seqs` |
| Prompt reading can borrow the "spare" compute | basalt runs 60% of prompt experts on the CPU (`--prefill-cpu-share 0.6`) because prefill has compute to spare while decode does not |

## 1.2 The roofline decides everything

For a weight-streaming decode step:

```
tokens/sec ≈ memory_bandwidth / bytes_per_token
bytes_per_token ≈ active_weight_bytes + kv_read_bytes + activations
```

Three levers, and each repo's specialty is one of them:

1. **Shrink the weights** → quantization. basalt: NVFP4 experts (E2M1 codes + UE4M3 scales) for MoE, Q6_K/Q8_0 dense;
   llama.cpp: the whole GGUF zoo; BitNet: 2-bit ternary codes (the theoretical floor).
2. **Shrink the reads** → don't touch weights you don't need, don't read KV you already have:
   - MoE: read only top-k of E experts (basalt's whole tiering system exists to make the *touched* experts cheap).
   - Prefix reuse: SGLang's RadixAttention, vLLM's prefix cache, basalt's conversation checkpoints.
   - Speculation: verify k draft tokens in one pass ≈ k accepted tokens per weight-streaming pass. basalt's window
     machinery, DeepInfer's MTP/DSpark, SGLang's EAGLE, vLLM's spec-decode all do this.
3. **Overlap the reads** → hide latency behind other work:
   - basalt: PDL (`griddepcontrol`) chains decode kernels so the next kernel's weight reads start during the previous
     kernel's tail; CPU expert pool computes while the GPU waits on a doorbell ring.
   - SGLang: two-batch overlap / zero-overhead scheduler; DeepInfer: async scheduler.
   - vLLM/Strata: CUDA Graph capture so a 30-kernel decode step launches in one replay (launch latency ~ 5–10 µs/kernel
     would otherwise dominate 1–2 ms steps at large models... and *does* dominate at 1-row batches of small models).

## 1.3 MoE changes the math — the expert union problem

A routed layer with E experts, top-k of k: R rows touch about `E·(1−(1−k/E)^R)` distinct experts. basalt's
`docs/design/batching.md` states it with numbers (Inkling: 8 of 128 → 1 row touches 8, 8 rows touch 51). Two regimes:

- **Experts in VRAM**: batching rows is nearly free (attention/launch cost is fixed; only expert reads grow).
- **Experts in RAM/file**: each *distinct* touched expert costs a bus copy or a CPU product, so batching *across
  conversations* can be slower than running conversations in turn — basalt measured −31.4% at 8 slots on two cards
  for DeepSeek, and kept batching anyway for one-code-path simplicity. This honest trade-off table
  (`docs/design/batching.md` "The MoE caveat") is the clearest statement of MoE scheduling physics in the collection.

The same physics explains DeepInfer's EPLB (expert parallel load balancer) and every "expert cache" in the collection.

## 1.4 The KV cache is the second model

At context length C, per-token KV state is `2 · n_layers · n_kv_heads · head_dim · bytes`. At 128K context on a
32B-class model this is *many GB* — larger than the weights. Hence, in order of sophistication:

1. Own a big tensor per session (llama.cpp).
2. Page it into blocks with a table (vLLM V1: block tables, free lists, COW; SGLang: TokenToKVPool + allocator).
3. Share pages across sequences by prefix (SGLang radix tree; vLLM hash-chain prefix cache; basalt checkpoint/restore).
4. Compress it (int8/q4 KV: basalt `--kv int8/q4_0/k8v4`, `kv_q4.cu`/`kv_q8.cu`; KV quant in vLLM/Strata; MLA latent
   compression in DeepInfer/basalt-deepseek41/hy4flash).
5. Bound it (sliding-window rings in basalt GDN/Hy4 layers; DeepInfer's SWA bounded replay; Strata's SWA handling).

## 1.5 Speculation converts bandwidth into acceptance rate

A draft model (MTP layer, n-gram, DSpark) proposes k tokens; the big model verifies all k in *one* windowed pass —
the same weight-streaming pass that would have produced 1 token. Expected tokens/pass = E[accepted] + 1. basalt's
`dl` (deck length: "tokens per window") stat and `acc` (acceptance) quantify it; its docs show drafted decode
≈1.5–2.3× plain decode (235.9 vs 129.2 tok/s on one card, `docs/design/batching.md` table). DeepInfer's
"confidence-scheduled verification" adds: use the drafter's confidence to decide *when* to verify (and how many
drafts), not just what.

## 1.6 Launch overhead and sync are the silent killers

At batch=1 decode, a model with 80 layers × ~15 kernels = 1200 launches per token; at 5 µs each that is 6 ms of pure
launch. Four cures, all present here:

1. **CUDA Graphs**: capture the whole decode window, replay by composition. basalt captures *per batch composition*
   ("one graph per composition", `docs/design/batching.md`); vLLM V1 captures per batch-size bucket; Strata same.
2. **PDL / programmatic dependent launch**: next kernel starts its weight loads during the previous kernel's tail
   (basalt `include/basalt/kernels/pdl.hpp` — verified, `griddepcontrol.wait` / `launch_dependents`).
3. **Persistent kernels + doorbells**: basalt's decode MoE kernel stays resident, polls a mapped-memory ring, and the
   CPU pool pushes finished expert results into it (`dec_moe_kernels.cuh` — verified).
4. **Async scheduling**: vLLM V1 async scheduling, SGLang overlap scheduler, DeepInfer "zero-overhead batch scheduler"
   — CPU prepares batch N+1 while GPU runs batch N.

## 1.7 The bandwidth hierarchy is the real architecture diagram

```
registers/smem  ~  TB/s, tiny      → tiles, codebooks, q8_1 activations
L2                ~  TB/s, MBs     → staged expert rows, segment tables
VRAM (HBM/GDDR)   ~  1.8–8 TB/s    → resident weights, KV, expert cache tier 0
peer GPU (NVLink/PCIe)  ~ 16–64+ GB/s → expert tier 1 (basalt "peer cards")
page-locked RAM   ~  10–25 GB/s    → expert tier 2 (CPU products)
file (NVMe/page cache) ~ 2–7 GB/s  → expert tier 3 (basalt reads through page cache with a floor)
```

basalt is the only engine in the collection that *builds its core around this table* — every routed expert lookup is
explicitly resolved to tier 0/1/2/3 per layer, per token (`dm_tier()`, verified in `dec_moe_kernels.cuh`), with
measured doorbell and tier-wait statistics folded back into the tier policy.

---


# PART 2 — basalt: THE BLACKWELL SPECIALIST

*Version analyzed: 0.5.6. Tree: `basalt-main/basalt-main` (~1,333 files, C++20/CUDA, CMake, MIT).*

## 2.1 Purpose and specialty

basalt is a **local inference engine for exactly one GPU generation** (NVIDIA Blackwell, compute capability 12.0 —
RTX 50-series) with hard-forked support for **five model families**: Qwen3.8-Flash-Next (`qwen4exp`, hybrid
GatedDeltaNet + QSA attention + MoE), DeepSeek-V4.1-Flash (`deepseek41`, MLA), Tencent Hy4-flash (`hy4flash`, MLA +
sparse indexer), Thinking Machines' Inkling 2 Mini (`inkling2`, looped attention), and Qwen3.8-27B (`qwen35`, dense).
It serves OpenAI- and Anthropic-compatible APIs from a Python server that drives a C++ engine process.

Its specialty, proved by the code: **vertical integration to one hardware target.** It has its own:

- container format (`.basalt`, §2.3),
- quantization layout for NVFP4 on Blackwell tensor cores (`NVFP4_PLANES`, type 45, TMA-ready scale tiles),
- four-tier expert memory system (VRAM → peer GPU → page-locked RAM → file) with *GPU-side* tier decisions and
  doorbell rings to a CPU worker pool,
- speculative decoding ("windows") that doubles as its batching primitive,
- bitwise-identity test culture (kernel parity tests, batch-identity, CLI identity).

**What it refuses to be:** general. The build *fails* if `CMAKE_CUDA_ARCHITECTURES` is anything but 120
(`CMakeLists.txt:46-51`), and shared code may not name a model (`tools/check_model_layering.sh`, enforced in CI).

## 2.2 The architecture in one diagram

```
Python server (serve/ runtime.cpp, protocol.cpp)         ── OpenAI/Anthropic HTTP, SSE
      │  spawns engine as subprocess; talks a line protocol (T <tok>, P <logprob>, ERR, STATS)
      ▼
Engine process (single C++ binary, bin/basalt)
  program/   CLI, options, plans (auto_plan, multi_gpu_plan, probe)
  serve/     session_engine, batch_round, decode_loop, request_*, grammar guard
      │ ModelAdapter (include/basalt/model/adapter.hpp)  ← the ONLY seam
      ▼
models/<arch>/   per-model forward paths + their private kernels
      │ uses shared
      ▼
kernels/cuda/    bf16_gemv, gqa_attn, gdn_*, window_gemm, native_mmvq, sampler, router...
kernels/cpu/     AVX2/AVX-512/VNNI expert GEMV pool + ggml-quant dot products
core/            loader, weights, expert tiers, VMM, pinned, prompt staging, checkpoints
prefill/         MMQ tensor-core path (llama.cpp-style), fp8/fp4/mxfp8 dense GEMMs
spec/            draft policy, suffix drafter (prompt-lookup), controller
vision/          its own vision encoder (mmproj reader, CUDA/CPU encoders, NVDEC video)
```

The layering rule is explicit: *shared code never includes a model's headers, and models never include each other*
(`adapter.hpp:1-5`). Everything a model offers to the engine is the `ModelAdapter`/`ModelSession` virtual interface
(§2.5).

## 2.3 The `.basalt` pack format — one file, everything

*(`docs/model-file.md`, verified against `include/basalt/core/model_format.hpp` references in code.)*

- 64 KiB header: magic `BASALTMF`, version 2, up to 511 named sections, each with offset, size, **SHA-256**.
- Sections 2 MiB-aligned (so `mmap` + `cudaMemcpy` work at page granularity; VMM can map sections without copying).
- Standard sections: `dense` (F32/BF16 projections), `gguf` (quantized non-expert tensors, llama.cpp names and types),
  `experts` + `experts.layout` (routed experts, one blob per expert in `[gate | up | down]` order + FP32 tail of
  scales `{s_gate, s_up, s_down, 0}`), `engram` (per-token side tables, E4M3 codes), `tokenizer/*`, `meta` (geometry,
  rope, hf_config, license), `vision/mmproj`, and per-model drafter sections (`mtp/*`, `dspark/*`, `dfly*`).
- **`NVFP4_PLANES` (tensor type 45)** is basalt's own layout for Blackwell: a `rows×K` matrix (rows %128=0, K%64=0)
  stored as two planes — E2M1 codes (2 per byte) then UE4M3 scales (1 per 16 values) in **512-byte tiles of 128
  rows × 4 groups**, row-block major. The doc gives the exact scale index formula
  (`docs/model-file.md:147-159`). This is the layout `window_gemm` reads with **TMA**; the doc notes it matches
  "NInfer's and Infernix's `block_scale_k16_m128x4`" *(doc)*.
- The converter (`tools/convert/convert.py`) is deterministic, SHA-verified, and streams shards; every rounding is
  recorded and reproducible (`--verify` re-runs each rounding and compares bytes).

**Design lesson:** the pack is *load-ordered*: sections are laid out so the one-pass placement of the loader
(§2.6) can stream them at disk speed with no seeks; expert blobs are fixed-size (3,981,312 B for Hy4) so the tier
system can treat "expert row" as an addressable unit.

## 2.4 Memory plan at startup

`LoadedModel::plan(req, LoadPlan&, sessions)` (adapter.hpp:298) is a two-phase design: **decide everything, then
place everything once**. The plan queues every byte read (VRAM copies, RAM copies, file-backed regions, VMM
reservations); `core::place_start` executes the queue in one pass while a progress bar tracks one figure across all
targets (`docs/running.md:8`). basalt computes memory floors before placing anything:

- `--vram-reserve-mib` (≥256 on Windows/WSL2, ≥128 Linux) — refusing below it because the driver would page VRAM;
- `--ram-reserve-mib` (default 2048) — a *runtime guard* that parks conversations when free RAM drops below it;
- the file-cache floor: "one prompt chunk's file reads and two layers' share of those experts, at least 4 GiB"
  (`docs/running.md:126-144`) — because experts in the file tier are read *through* the OS page cache.

Sessions (slots) are created at plan time when they affect sizing. Per-session state (KV cells, GDN recurrence
state, convolution rings, drafter context, sampler) is counted ×N; the forward *scratch* is shared by all sessions
because the engine runs one forward call at a time (`docs/design/batching.md:79-84`).

The placement pass itself is a masterpiece of load ordering *(doc, `docs/adding-a-model.md:26-39`)*: the `LoadPlan`
announces one total byte count, then places everything **in one unbuffered pass on a thread pool** — card-bound
ranges first (main card, then peers), each streamed through small pinned staging buffers, then RAM-bound ranges.
The RAM tier is allocated by the plan, receives its pages as the pass reads into it, and is pinned only once its
reads have landed — "a start holds no RAM before its bytes arrive", so the VRAM the pin will map stays free during
loading. Result line: `loaded 76.8GiB 30.1s cuda0=12.5GiB ram=64.3GiB`.

## 2.5 The adapter seam — how a model plugs in

`include/basalt/model/adapter.hpp` is the whole plugin contract. The essential members:

- `ModelDesc` — geometry the shared code needs (layers, embedding, vocab, experts, expert blob ggml types).
- `ModelSession` — per-conversation state + operations:
  - `decode_window(DecodeRequest)` — the solo path: a window of 1..max_window rows (anchor + drafts);
  - `prefill_chunk(PrefillRequest)` — read part of a prompt; supports `progress`, `live`, `stop` callbacks and
    `rows_after` (how far back state must be exact — enables "prompt_skip" far-row short-circuits);
  - batching: `batch_rows()`, `decode_batch(sessions, reqs, n)`, `decode_kept(...)`, `draft_batch(...)` — defaults
    fall back to per-session calls, so a model can adopt batching incrementally;
  - drafting: `draft_begin/draft_end` (with per-draft acceptance `chance[]` and a `need` callback so the drafter can
    stop early), `own_window` (a drafter with its own stop rule), `copy_drafts` (prompt-lookup eligibility);
  - state: `running_state/running_restored` (checkpoint bytes at a position), `save_cells/restore_cells` (KV
    park/restore), `set_low_memory` (idle sleep), `set_vram_reserve` (lend VRAM via `POST /v1/vram`).
- `LoadedModel` — `plan()` + `attach()` two-phase start.
- Registry by `arch` string, explicit registration (`models::register_builtin_models()`), so link order never
  decides what exists (adapter.hpp:393-407).

**Design lesson:** the engine is *seam-first*. The window loop (§2.7) is templated on the request class `B` and every
call is inlined — "a window pays no indirect call" (`decode_loop.hpp:1-4`) — while the model boundary stays a
virtual interface used only at round granularity.

## 2.6 The decode loop — `src/program/serve/decode_loop.hpp`

One `Request::decode_loop<B>()` drives any model (verified, 231 lines). Per iteration:

1. `T = b.draft_window()` — how many rows this window holds (1 if no spec; else policy-decided from draft chances).
   The **first** window absorbs remaining prompt tokens (`T = n − fold_p0`, rows before `e0` are forced, not emitted).
2. `b.lookup_window(T, from_sfx, sfx_match)` — prompt-lookup ("suffix") drafting may replace/augment model drafts.
3. Stage tokens+positions; penalty tails per row; `tier.before_window` (adaptive tier step).
4. `b.run_window(T, e0, TB)` — the forward. `TB>0` means a *paired* window (draft launched into its shadow).
5. Accept: `e0>0` forces prompt rows; else `b.accept_drafts(T)` — verify against either the model's own draws
   (greedy) or the drafter's proposal (speculative sampling, `DecodeRequest::drawn_drafts`).
6. Grammar guard may resample one row under a mask; logprobs rows are read *before* commit.
7. Commit + emit: `b.commit(keep, ...)` persists accepted rows; **the next draft launch goes first** and the commit,
   adaptive round, and output writes run "in its shadow" (decode_loop.hpp:146-188) — pipelining as a loop invariant.
8. Stats per window: `acc`, `dl` (tokens/window), tier hit rates, PCIe share.

The batch path (`batch_round.cpp` + `model/batch_driver.hpp`) is the same loop generalized: a *batch window* is a list
of **segments**, each segment one session's rows at consecutive positions; one CUDA graph per composition
(sessions × row counts), one sync per round; `decode_kept` settles each session's accepted rows before drafts.

## 2.7 The decode MoE tail — the engine's signature kernel (verified walkthrough)

Files: `src/models/qwen4exp/kernels/dec_moe.{cuh,hpp}`, `dec_moe_kernels.cuh`, `dec_moe_peer*.cu`, `dec_moe_host.cuh`.

Design: **the GPU decides the tiering, every layer, per window.** `dm_route_kernel` (dec_moe_kernels.cuh:10):

1. `pdl_trigger()` then `pdl_wait()` — the kernel launches during the router's tail (PDL2 chain) and only reads the
   router's ids after the wait (dec_moe_kernels.cuh:14-16).
2. Every `(token, expert)` entry (n_tok × k ≤ 128 entries, one block-wide pass, kDmThreads=256) is classified:
   `dm_tier(a,e)` → 0 = VRAM cache, 2 = peer card, 3+ = extra peer, −1 = CPU pool. Invalid/duplicate ids also go to
   the CPU pool (a safety valve that *cannot* produce wrong results, only slower ones).
3. Entries are **grouped by distinct expert id** (device-resident ones) with a block-wide grouping scan (`dm_group`,
   dec_moe.cuh:46-82): each distinct expert is staged/loaded once and computed for all its rows — the MoE union made
   explicit in hardware.
4. Block 0 publishes the **plan** (`DmPlan`: group starts, per-entry destination rows, device pointers
   `cache_base + slot*blob`) and the **doorbell ring** (`DmRing` in mapped host memory: ids, kinds, counts) that the
   CPU pool and peer cards consume; other blocks quantize the FFN input to `q8_1` (256 values/thread-row) into device
   scratch and, when a tier needs it, into mapped memory. The last block rings both doorbells
   (dec_moe_kernels.cuh:7-9).
5. The persistent MoE kernel computes VRAM-resident expert rows (NVFP4 planes), polls the ring for CPU/peer
   completions, and accumulates into the output rows; `dm_stat_record` (dec_moe.cuh:23-41) folds per-tier wait times
   into counters bucketed by #peer experts, #cpu experts, and per-layer — the numbers that drive the adaptive tier.

`dec_moe_peer_q{0,1}_m{0,1}.cu` are pre-instantiated peer variants (quant × mode) so the peer card runs the same code
without JIT; peer results land via mapped memory, and the "peer cap" (`a.peer_cap`) bounds how many distinct experts a
peer takes before the rest fall back to CPU — admission control on the slowest link.

**Design lesson:** instead of a *host-side* dispatcher guessing tiers, the resident kernel *is* the dispatcher: it sees
the true union, groups it, and overlaps CPU compute with its own GEMV, with measurement built in.

## 2.8 The decode GEMV family (verified)

`src/models/qwen4exp/kernels/s_gemv.cu` — the "S-family" (S2/S4/S8 code widths) GEMV: **one thread per output row**,
FP32 accumulation, no shared memory, no vector loads — "naive per the phase rule" — but templated on code width with
per-tensor attributes (code bias, group size, codebook, offset plane) as *runtime* args, because the manifest supplies
them per tensor (s_gemv.cu:1-14). Two measured lessons in the file:

- The IQ4_NL codebook in `__constant__` memory is **2× slower than the whole kernel** for divergent reads; the hot
  path copies it to shared memory once per block (`decode_tbl`) (s_gemv.cu:19-45).
- Activation contract is a property of the *tensor*: 2-bit → quantize activations to Q8_0 (`s2_gemv_q8`); everything
  else → Q8_K (`s_gemv_q8k_split`), with the 292-byte/256-element Q8_K block (d, qs[256], bsums[16]) read directly —
  ggml-compatible strides so a ggml-quantized buffer passes straight in (s_gemv.cu:47-60; layer.cpp:44-56).

`bf16_gemv.cu`, `native_mmvq.cu` (ggml-type decode GEMV with Q8_1 activations), and the head kernels (`q6k_head.cu`,
`q80_vhead.cu`, `q5k_head.cu` — the vocabulary projection at Q6_K/Q8_0/Q5_K) complete the decode family.

## 2.8b `window_gemm` — the windowed weight product (verified)

`include/basalt/kernels/window_gemm.hpp` is the contract; `window_gemm*.cu` the implementations (F8 / NVFP4 / BF16 /
Q8-planes variants, plus a sliced variant). It computes the products of a decode window: **up to 16 activation rows
against a weight matrix, the matrix read once at memory speed** (hpp:1-2). The design, from the header comment and
API:

- Activations are bf16 rows (`pack`/`norm_pack` stage them; `norm_pack` fuses RMS-norm into the packing).
- Weights: E4M3 codes, or NVFP4 E2M1 codes × UE4M3 group scales, converted to bf16 **in registers — both exact
  conversions** — then `mma m16n8k16` (bf16 in, fp32 accumulate) *with the window's rows as the mma columns*, 8 rows
  per mma (hpp:4-5). Q8 planes: int8 codes × fp16 scales.
- **Row invariance is enforced by construction**: "A column's sums never meet another column's, and the order of a
  row's sums … depends only on the shapes of the call's matrices: a row's bits do not depend on T or on what the
  other rows hold" (hpp:5-9). Split-K partials land in a workspace of `[slices][16][rows]` with per-tile `tickets`,
  added back in slice order — deterministic reduction, not atomics.
- Up to **three matrices per launch** with an epilogue: `Store`, `Add`, `AddBf16` (residual, rounded once),
  `SwiGLU` (gate+up fused, silu×, and the result also re-packed as bf16 activation rows for the next product).
- Every call starts as a **programmatic dependent inside a PdlScope** and stages its first weights before its wait
  (hpp:11-12). `plan_device` fixes the K-slice count per device (a peer card plans as the main card so rounding
  matches).

This is the keystone that makes basalt's whole batching story legal: the window GEMM's math is *identical* whether
the window holds 1 row or 16, from one conversation or eight, so the only difference between solo and batched decode
is which rows ride along.

## 2.9 The prefill path (verified overview, details in §10)

- `src/prefill/mmq/` is a **llama.cpp-derived MMQ** (quantized-A × quantized-B tensor-core GEMM): `mmq.cuh` driver,
  `mma.cuh` mma fragments, `mmq_load_tiles.cuh`, `mmq_vec_dot.cuh`, `vecdotq.cuh` (per-type dequant), `quantize.cu`
  (activations → Q8_1), and **one instance TU per quant type** (`instances/mmq_q6_k.cu` … `mmq_nvfp4.cu`) so compile
  times stay sane. This is the compute-bound path for prompts.
- `src/prefill/fp8_gemm.cu`, `fp4_dense.cu`, `moe_fp4.cu`, `moe_mxfp8.cu` — Blackwell-native paths for the NVFP4 packs
  (TMA + tcgen05-class ops per CMake's "NVFP4 tensor cores, TMA, Blackwell instructions" comment, CMakeLists.txt:43).
- Long prompts are chunked (16,384 tokens; 32,768 for NVFP4 packs) and **60% of prompt experts are computed on the
  CPU pool** (`--prefill-cpu-share`, `docs/models/qwen38-flash-next.md:41-42`) — prefill has CPU-parallel slack that
  decode does not, so the expert stream is split by measured rates.
- With several cards, prompts can pipeline across them; short fresh parts (≤64 tokens) go through decode windows
  (`--short-read`).

## 2.10 The KV cache and expert tiers

- **KV**: fp16 default; `--kv int8|q4_0|k8v4` shrink it (dedicated kernels `kv_q8.cu`, `kv_q4.cu`, `kv_stream.cu`).
  "Elastic KV" (above 32K context) backs the first 32,768 cells per session and grows/shrinks by borrowing the
  *expert cache's* tail — VRAM is one pool and the two caches negotiate (`docs/models/qwen38-flash-next.md:32-37`).
  Idle conversations' KV moves to RAM after 15 s.
- **Expert tiers** (core/expert_*.cpp): tier 0 VRAM (adaptive, hit-rate-driven), tier 1 peer cards (up to 3; Ada
  allowed with `PEER_ADA` peer kernels for Q8_1/Q2_0 rows), tier 2 page-locked RAM with a CPU worker pool
  (AVX2/AVX-512/VNNI dot products, `kernels/cpu/*.cpp`), tier 3 file through the page cache with floors. `serve/tiers.cpp`
  steps the adaptive policy between rounds; `probe` measures per-path rates (`PROBE rates`) to seed the policy.
- **The adaptive tier, precisely** *(doc, `docs/configuration/adaptive.md`)*: routing counts (decayed ×0.85 per
  round) rank non-resident experts; a round swaps the top `adapt-swaps` (default 96 — about 2.6 MiB per NVFP4 expert
  each way) in for the least-routed residents, in three phases: copy out → copy in on a side stream → use, beside
  decode windows, every `adapt-every` (default 1) windows. Because rounds count *windows* (whose sizes follow draft
  outcomes, never the clock), greedy output stays identical run-to-run for the same session history. Measured:
  aggressive-but-lazy settings (`adapt-every 64`) cost 20–33% on topic changes; defaults win.
- **Conversations**: two checkpoints per slot (end of system prompt, last turn) are saved *at link speed* into
  page-locked buffers ("a save runs beside the first decode window", `docs/models/qwen38-flash-next.md:24-26`), so
  shared system prompts are read once; a disk conversation cache (`--conversation-cache-disk-mib`) parks ≥8K-token
  conversations with LRU eviction and hash binding.

## 2.11 Speculation — MTP + suffix drafts + policy

- Drafter: the pack's MTP layer (`decode/mtp/*.cpp`) — a draft forward pass reusing the target's embeddings/head with
  its own KV store; drafts are drawn with their calibrated acceptance chances.
- Suffix drafter (`spec/suffix_drafter.cpp`): fills a window from *earlier repeats in the context* (prompt lookup) —
  default 3; combined with MTP by the policy.
- Policy (`spec/draft_policy.cpp`): window length from draft chances (joint of calibrated per-draft acceptance), a
  separate policy for solo vs batch rounds, `own_window` stop-rule support (Flash-Next's chain decides its own
  length), early stop via the `need` callback.
- Guarantee: "output is exactly plain decoding's" — verification keeps the greedy tokens bitwise
  (`docs/models/qwen38-flash-next.md:50-51`); the identity is enforced by tests (§2.13).

## 2.12 CUDA graphs, PDL, and the doorbell pattern

- Graph capture per composition: the batch driver captures the layer walk for a given (sessions, row-count) and
  caches the most recent ones; positions/tokens are staged per row so "a captured graph replays at any positions"
  (`docs/design/batching.md:44-46`). Host-steering models (Hy4 places experts between per-layer graphs) opt out with
  `batch_captured=false` and keep their own graphs for the stretches between.
- PDL2 (`kernels/pdl.hpp`, verified): `PdlScope` + `launch_pdl` wrap the decode chain; each kernel stages its
  *weights* before `pdl_wait()`, so weight reads of kernel N+1 overlap the tail of kernel N. The doc-comment in
  pdl.hpp:16-20 states it exactly: "each stage's weight reads begin during the previous stage's tail."
- Doorbells: `elementwise.cu` hosts the ring kernel; mapped pinned memory carries `DmRing` to the CPU pool; the
  persistent kernel's wait stats quantify what the overlap bought (dec_moe.cuh:21-41).

## 2.13 The verification culture (basalt's quiet superpower)

- **Kernel parity tests**: every stateful/segment-aware kernel must produce *bitwise* identical results when several
  conversations share a call vs. run alone (`<model>_kernels_parity`, batching.md:253-255).
- **Batch check** `--diag-batch-check`: windows of 1–3 rows batched in order/reverse/pairs — every row's pick bitwise
  equal to its solo window.
- **Serve identity** `tools/batch_identity.py`: every slot's greedy tokens at 1/2/4/8 slots must equal the one-slot run.
- **Probe**: `basalt-probe` measures per-path rates (host→device, tier latencies) so plans are made from measurements,
  not guesses; stats pages expose live tier maps (640 sampled experts, `docs/running.md:66-69`).

This is why the engine can be aggressive (persistent kernels, PDL, CPU pools, tiering) *and* correct: every risky
overlap is bracketed by an identity test.

## 2.14 Numbers the repo itself publishes *(doc, hardware-labeled)*

- Flash-Next, one 400 W RTX 5090, int8 KV, expert cache pinned 8600, 256-token slots: plain decode 129.2 tok/s
  (1 slot) → 311.8 (8 slots); drafted 233.2 (1 slot, warm) → 307.7 (8 slots) — batching.md tables.
- DeepSeek two cards: batching *loses* at ≥4 slots (−11% to −31.4%) when experts live in RAM — published honestly.
- Grammar overhead measured: ~µs/window (decode_loop.hpp:219-222 logs it).
- Video: 30 s 720p clip → 8,202 prompt tokens → first token 2.7 s cold (NVDEC decode on GPU) (running.md:190-191).

## 2.15 The quality methodology — every rounding has a number *(doc, `docs/precision/qwen38-flash-next.md`)*

basalt documents **where every stage rounds and what each rounding costs**, with paired KLD measurements and 95%
confidence intervals against a BF16 reference. The per-stage table (precision doc:26-39) assigns a format and an
arithmetic to every stage: experts (GGUF blocks or NVFP4, q8_1 activations, fp32 scales), dense projections (Q6_K/Q8_0,
int8 tensor-core dots, exact int32 per 32-block), hyper-connections (int8 + fp16 scale per 32, `hc8`), head (Q8_0 or
Q6_K two-stage), KV (fp16/int8/q4_0/k8v4), GDN state (fp32). Findings worth stealing:

- **Only one default rounding measurably costs quality**: Q6_K dense projections (≈0.006 KLD). Everything else ≈0.001
  or below; int8 KV is *lossless* by their gate; int8 activations nearly everywhere are lossless.
- **Prefill is a different computation** — fp16 cuBLAS GEMMs, int8 MMQ, and FP4 W4A4 tensor cores (`mma
  kind::mxf4nvf4`) for NVFP4 experts at chunks ≥1,024; the quality gate scores decode only, and prefill
  roundings are measured separately (FP4 vs MMQ: KLD +0.0018 at 2K prompts; 17–19% faster).
- **The two-stage verify head** (precision doc:190-203) is the standout idea: the 248,320-row output head is not read
  fully per verify column. For Q8_0 heads, each row is stored as *bit planes*; a **screen** reads block scales + bits
  2–7, computes an interval that provably bounds each logit, and only rows whose upper bound reaches the column's
  K-th largest lower bound are scored exactly — **lossless by proof** (K=1 greedy: 2 exact rows per column on
  average; 350 µs vs 439 µs). For Q6_K heads, a 2-bit copy pre-screens and rows within a margin of the top-64 are
  rescored (99.97% top-64 recall; +0.0022 KLD, ≈1.5%).
- **Drafting never changes output**: 275/275 greedy prompts identical, 62,271/62,271 logit rows bit-identical with
  `--spec 7` vs `--spec 0` (tiers pinned). Sampled requests may differ only in *which* random draw each position
  uses. `--relaxed-drafting` (opt-in, warned) trades total-variation distance for +5–20% tokens/window, with the TV
  quantified (P=0.3: +11.9% gain / 0.072 TV).
- **Lossy routing flags are opt-in and warned**: `--route-prior` (add a log-prior to router logits) and
  `--route-tail-skip` (skip tail experts when k misses) — each named in a start warning; `basalt-bench` marks such
  runs LOSSY; community benchmark rows refuse them.

**Design lesson:** aggressive quantization + aggressive speed tricks + *a measurement culture that prices every
approximation* is how you get both. The quality gate is part of the build system, not an afterthought.

## 2.16 The loader and the memory hierarchy, precisely *(verified)*

### The container, byte for byte
`include/basalt/core/model_format.hpp`: magic `BASALTMF`, version 2; 64-byte `FileHeader`; 128-byte `SectionEntry`
(`name[64], offset, bytes, sha256[32]`); sections 2 MiB-aligned "so it can be mapped, read with O_DIRECT and backed
by huge pages" (:4-7); tensors 4096-aligned. `ModelFile::register_gguf_view` reconstructs a `VirtualGguf` so GGUF
tensors resolve to *absolute file offsets* — loaders read GGUF tensors in place inside the pack
(model_file.cpp:379-421). The `dense.index` is a flat 19-field text row per tensor; a malformed row **refuses
loudly** — "a wrong offset decodes to a plausible weight" (weights.cpp:183-195). The arena is sized from a header
line alone (`# align %d pool %llu`) *before any load* (weights.cpp:80-109), and fp16 scale planes are widened to f32
on the way in, so the arena always holds 4-byte scales (weights.cpp:293-305).

### The one-pass placement (`core::Loader::run`, src/core/loader.cpp:479-747)
- Items are (file range → destination), with optional elementwise conversion (`Copy, Bf16High, WidenF16, ToF16,
  Bf16ToQ8_0, Bf16ToQ4_0`); adjacent host items **coalesce**; a second plan's reads matching a first plan's device
  items become **copies from VRAM** — "the file is read once for both" (`append_reusing`, loader.cpp:197-224).
- Files open twice: `O_DIRECT`/`FILE_FLAG_NO_BUFFERING` *and* a buffered fd; direct path only when file pos, dst and
  length are all 4096-aligned and no conversion — else 16 MiB chunks through per-worker **pinned staging** (2 slots
  each, double-buffered with per-slot events on per-worker per-device streams).
- Device tasks are `stable_sort`ed so **each card's share completes before the next card begins** — "the drive is
  slower than any card's link" (loader.cpp:527-532). Of a pool ≥6, `kRamFirst = 3` workers take RAM reads queued
  before the last card item so the drive stays saturated.
- `DirectFile` keeps a queue depth of 16 issuing threads (Windows IOCP) or 256 blocking pread threads (POSIX
  O_DIRECT) — "the thread count is the queue depth" (direct_file.cpp:397).

### VMM — arenas that resize without moving
`src/core/vmm.cpp` resolves `cuMemAddressReserve/Map/Unmap/SetAccess` through `cudaGetDriverEntryPointByVersion`
(no driver-link). Two users:
- `ExpertCache::open_segmented` (expert_cache.cpp:146-192): one reserved address range for the whole expert-slot
  arena, backed segment-by-segment — `shrink` unmaps the tail, `grow` maps it back, **addresses and captured CUDA
  graphs stay valid**.
- `KvArena` (decode/kv_arena.cpp): page-major layout per array (first *n* pages of every array = a prefix);
  `map(cells)` zeroes new pages on the legacy stream + device-syncs before returning; `unmap` gives back whole
  extents past the cut. "The addresses never move, so the captured graphs and every kernel argument that points
  into a pool stay valid" (header:3-6).

## 2.17 The expert tier system, precisely *(verified)*

### Sizing (`ExpertTier::open`, expert_tier.cpp:74-286)
`one_each` = Σ rounded blob bytes → VRAM slots → peer cards (each `PeerExperts::open_plain`, then prompt-share
buffers *before* RAM is sized) → RAM places (`ram_tier_room` minus budgets) → the rest file-backed. Budget math:
`pin_tracking_bytes = pinned/36` (driver per-page tracking), `pin_mapping_bytes = pinned/512` (VRAM page tables),
RAM room `= above − (above+36)/37` when pinned; file-cache floor ≥4 GiB computed by a 16-iteration monotone fixpoint
(ram_load.hpp:71-130). RAM spans pin with `cudaHostRegister(PORTABLE)`, sliced at page-aligned object boundaries on
refusal; after pinning, `devices_allocate` re-verifies cards still work ("pin less with a smaller
--resident-budget-gib").

### Lookup resolution (`ExpertTier::lookup`, expert_tier.cpp:779-823)
Per routed id: the layer's queued copies land → file-read misses start → then per id: resident slot pointer
(`++hits_`) / peer slot pointer / host blob pointer (pinned RAM or mmap) with `again[i]` = repeat-within-64-tokens
or `count_use ≥ 12` (promotion signal). Cache admission **never evicts** — `admit` returns the resident slot or the
next free slot in the layer's own range (arrival-order admission bug explicitly documented and fixed).
`verify_slot` reads a slot back and `memcmp`s — "THE ONLY THING THAT SAYS THE CACHE HOLDS THE EXPERT IT CLAIMS TO".

### Miss distribution — the link arithmetic (tier_policy.hpp:222-239)
`bus_count(pinned, file)`: misses go **half to the CPU (rounded up)**, half to the bus; of the bus share, half go
over the *peer's own link* into 4 scratch slots — "A copy takes longer than a CPU expert, so one link carrying as
many misses as the CPU ends well after it". Promotions queue claims on LRU victims (`oldest_slot` with a
`victim_half_life` = least-looked-up; home slots copy their bytes to the spare RAM place before being reused);
**bus-gap scheduling** (`mark_gap`/`issue`/`pump`): promotion/peer streams wait on a gap event recorded on the main
stream and emit at most N 1 MiB pieces, each preceded by a 4-byte memset — "A copy engine takes copies in the order
they were queued", so a decode-window's copy slips in after at most one piece (expert_tier.cpp:1017-1104).

### Peer experts (peer_experts.hpp)
A second GPU runs **the same kernels** ("an expert gives bit-identical rows on either card"). The host never
launches on the peer: `arm` queues a wait on a **mapped host word**, then quantize→H2D→grouped kernels→scatter as a
pre-queued chain; `raise(layer, ids, kind)` writes the plan and flips the word. Peer adaptation swaps most-routed
experts in over its own refill stream; `sleep/wake` hands all slot VRAM back to the driver.

## 2.18 The CPU pool — a flat batch, not a ring *(verified)*

`kernels/cpu/pool.hpp`: the pool runs **one flat batch per layer** — "the host must SUM all ten outputs before the
next layer starts, so a layer is a barrier by construction". Protocol: `head_` is one 64-bit `epoch|njobs|index`
word; claims are CAS valid only for the current epoch (late workers touch nothing); `done_` counts jobs, not parked
workers; every contended atomic gets its own `alignas(64)` line. Workers spin 20 ms, yield every 50 µs, then sleep
on a CV; a 60 s stall stops the process. Sizing: one worker per **physical** core ("never onto an SMT sibling ...
halves the useful bandwidth"), P-cores then half the E-cores on hybrids, capped by the cgroup CPU quota (walked to
the tightest v1/v2 limit). Expert math: experts stay in GGUF form; activations quantize to the weight type's
`vec_dot_type`; per ISA hand kernels — AVX-512/AVX2 with VNNI variants for iq and nvfp4, CPUID probing reports
missing features by name; a 64-row × 8-token tiled multi-token path, with down-projection parts prefetching while
their expert's intermediate is still quantizing.

## 2.19 The serve protocol — engine ⇄ server *(verified)*

One resident `basalt --serve` child, driven over stdin/stdout lines (serve/engine/process.py:3-31):
`INFO k=v`… → `READY <ctx>`; solo: `GEN <max_new> [k=v] <ids>` → stream of `T <id>` / `PP <read> <total>` /
`P <id> <lp>…` / `DONE …`; batch: `BGEN`→`BADM`, per-slot `BT <slot> <id>` / `BDONE <slot> …`, `BSTOP`,
`BYIELD <slot>`→`YIELDED` (cooperative preemption of a long prompt at a chunk boundary); plus `VRAM`, `QUIT`,
`ENC`/`ENCV` (image encoding), `STATS` (the server pulls per-slot stats with `XSLOT`/`XMAP` console lines). The
engine's stdin reader uses raw `read(2)` because "glibc's exit() flushes every stdio stream and waits for stdin's
lock" (protocol.cpp:136-160); all output is one `fwrite`+`fflush` so lines never interleave.

## 2.20 Speculation internals — the policy stack *(verified)*

- **Controller** (spec/controller.cpp): maximizes `E[committed tokens]/T(step)` over none | lookup(k) | MTP(k),
  with EMA per-position MTP acceptance (prior 0.86), per-match-bucket lookup priors {0.35, 0.6, 0.8, 0.92}, and a
  5%-gain floor before leaving plain decode. Its cost model composes dense-ms, CPU-miss-ms (× distinct-expert
  ratio), sync, and k·draft cost — measured, not guessed.
- **SuffixDrafter**: two open-addressing tables — every trigram (4 hash ways) and every 8-gram; a proposal checks
  both, extends matches backwards to 32, longest/most-recent wins; ~128–256 B/token.
- **The cumulative keep rule** (core/draft_cum.hpp): draft probability → binned observed acceptance (8 bins);
  keep while `Π acc(p_i) ≥ threshold`; the threshold **scales with the pack's CPU cost** (1.0→1.5 as CPU-served
  bytes/expert-slot goes 1.1→3.5 MB) — when experts are slow, drafts must be *more* sure to be worth verifying.
  Per-request adaptation decays obs/exp 0.97 and slides toward 0.25·scale on over-acceptance.
- **The drafter's own graphs** (decode/mtp/graphs.cpp): `round_exec_[tier][T]`, per-chain-step `step_exec_[tier][j]`,
  and the **conditional chain graph** — the round plus chain steps in ONE graph where step j is an **IF node** on
  "draft j−1's probability passes the cumulative rule" — the window-length decision made *on the device*, inside the
  graph. Draft tokens stage through mapped pinned memory (host-written records copied by the graph's first nodes);
  the host spins on mapped outputs with a periodic `cudaStreamQuery` fallback, and late chain steps complete
  beside the next window and are harvested without waiting (`draft_more`).
- **Batched drafts** (mtp/batching.cpp): per-slot draft KV stores; segments' rows deferred (≤32) and flushed in one
  pass; the verify window's residual rows kept in a 16-row ring so slots draft one after another.

## 2.21 The sampler — one GPU kernel chain, Philox-purposed *(verified)*

Chain: penalties → top_k → top_p → min_p → temperature → pick (temperature *after* truncation; llama.cpp-
compatible order), entirely a device kernel ("`logits` AND `out` ARE DEVICE POINTERS", sampler.hpp:54-58). Lists
≤64 take narrow split paths; longer take a wide sort path. Penalties read per-row histories staged per row
(`penalty_rows`) so "drafting cannot change which tokens are penalised". Sampling is **counter-based Philox**
(4×32-10): draws keyed `(seed, absolute token index)` with three *purposes* (pick/draft/keep) so "no two of a
request's draws share a number" — a batch can be sampled in any order and a run is reproducible. Speculative
sampling is in-kernel: keep draft with `min(1, p/q)` else draw from `max(p−q,0)` renormalized. Greedy paths include
thread-block **cluster** kernels (8 CTAs/row) and a fused draft-head tail; split variants are parity-pinned to the
same token bit-for-bit.

## 2.22 The tokenizer — BPE speed tricks *(verified)*

`program/tokenizer/bpe.cpp`: hand-rolled JSON *scanner* (no DOM) to load vocab/merges; GPT-2 byte alphabet undone at
load; merges in an open-addressed table keyed by `(left,right)` pair; a 200k-entry **piece memo** (flat arena,
mul-xor hash); two merge loops — ≤48 symbols linear rescan with memmove compaction, longer pieces a doubly-linked
list + min-heap of `(rank,pos)` with stale-entry skipping; `ignore_merges` checks the whole-piece table first;
special-token literals bucketed by first byte with a memchr fast path. The per-codepoint class table is force-built
at load ("not on the first request").

## 2.23 Probe — the engine measures its own hardware *(verified)*

`PROBE rates` emits: per-GPU `mem_peak_gbps`, per-link `h2d_gbps/d2h_gbps` (1 GiB as four 256 MiB bursts on the
default stream, **fastest of the four** — "the median would still follow a disturbance that lasts through half the
bursts"), all-cards-at-once copy rate, host-RAM read rate (2 GiB, one thread per physical core, best of 8), CPU
expert microbench (median µs/entry), and the *peer's real path* measured through 24 armed one-token rings. These
numbers feed the card plan, the prompt-split pipeline order, share pricing, and the adaptive tier's costs. The
startup line `h2d_gbps` in `/metrics hardware` is this probe.

## 2.24 basalt's design rules worth copying verbatim

1. **"One graph per composition"** — capture keyed by the *shape of the batch*, not per request.
2. **"Graphs re-read input buffers at replay, not kernel arguments"** — anything per-step must be *data* in device
   buffers (graph.hpp:8-27). Waits inside graphs must poll events, never spin on memory alone.
3. **"The addresses never move"** — VMM-backed arenas so graphs and kernel arguments survive resize.
4. **Layer is a barrier** — the CPU pool's flat-batch protocol exists *because* the next layer needs the sum.
5. **Refuse loudly on layout doubt** — "a wrong offset decodes to a plausible weight"; `verify_slot` memcmps.
6. **Lossy ≠ silent** — every output-changing flag prints a warning; benchmark rows refuse them.
7. **Measure the probe, publish the table** — every default in the docs names the hardware it was measured on.

*(More basalt kernel internals — window_gemm/NVFP4 GEMM, QSA, GDN recurrences — are walked in Part 10 with the
comparative kernel analysis, and were verified against the tree.)*

---


# PART 3 — DeepInfer: THE HYPERSCALER PRODUCTION FRAMEWORK

*Tree: `DeepInfer-main/DeepInfer-main` (342 files). DeepSeek's open-sourced inference core — the offline-inference
slice of what serves their production fleet. Targets NVIDIA SM100 (B200-class, CUDA 13) and Huawei Ascend 950
(CANN 9.2), one model: DeepSeek-V4.1-Flash.*

## 3.1 Purpose and scope — read the exclusions first

The README's honesty is the spec: included are *optimized kernels, model and sampler runtime, parallelism
(attention DP / balanced CP, MoE EP + EPLB), DSpark + confidence-scheduled verification, SWA bounded replay,
asynchronous (zero-overhead) scheduling, batch-invariant inference, deterministic sampling, structured outputs*.
**Explicitly excluded** (README.md:38-42): the KV-cache *system* (a 3FS-backed cluster service), prefill/decode
disaggregation, and DP load balancers — "tightly coupled to our internal infrastructure"
(`doc/inference_deployment_qa.md`). But the *hooks* ship: `EngineType.PROMPT`/`COMPLETION` engines, documented
virtual stubs (`LLMEngine.init_pd_split()`, `pe_do_save_kvcache()`, …, `llm_engine.py:787-857`), kvstore-grain
(128-token) state save/restore with SWA rings (`worker/cache_engine.py`), and an in-GPU paged block manager
(`csrc/engine/block_manager.hpp`).

**Design lesson:** a serving framework is *engine + storage + routing*. DeepInfer open-sources the engine and the
interfaces to the other two; the deployment QA doc describes the missing half (3FS storage with EC 10+2,
hash-chain prefix matching, quadratic prefill budget solving, DualPath decode LB) precisely so you can rebuild it.

## 3.2 The architecture in one diagram

```
Python (deepinfer/)                        C++ (csrc/, the deepinfer._C extension)
entrypoints/llm.py   LLM façade            engine/scheduler.hpp    C++ Scheduler (batch formation,
engine/llm_engine.py step loop, RPC         engine/mtp_varlen.hpp   dp-voting, LCFS, preemption,
worker/worker.py     Fwd→PostPrev→Sample    engine/sequence.hpp     confidence-scheduled varlen sizing)
worker/model_runner  graphs, sampling      engine/zos.cpp          ZOS fresh-token remap
worker/cache_engine  KV + StateBlocks      engine/prepare_sample   pinned sampling packing
model_executor/      DeepseekV4.1 model    engine/input_metadata/  per-step device tensor builder
  layers/tilelang_ops/  custom kernels     graph_timer/            CUDA-graph timing
  eplb/               load balancer
vendor/: FlashMLA · DeepGEMM · DeepEP · DeepSelect (submodules) + TileKernels + TileLang (pip)
```

The split of duties is unusually clean for a Python stack: **the C++ Scheduler owns batch formation** (GIL released,
block-manager mutex held), **Python owns the step loop**, and **TileLang owns the kernels**.

## 3.3 The engine lifecycle (verified)

`LLM.generate` → `LLMEngine.add_request` (creates C++ `Sequence`, optional async structured-output matcher build,
`scheduler.add_sequence`) → `LLMEngine.step()`:

1. `scheduler.schedule()` — C++ batch formation (below);
2. clone/zero states if the scheduler forked sequences (copy-on-write on tail blocks);
3. `_run_workers("execute_model_step")` — driver worker runs the round:
   **Forward current step → Post-process *previous* step → Sample current step** (`worker/worker.py:88-189`).
   That three-phase round *is* the zero-overhead scheduler: last step's CPU post-processing overlaps this step's
   forward, and ZOS defers further work to the next step (`prev_step_state`);
4. outputs come back as pooled `RequestOutput` handles (uint64 ids, `RequestOutputPool`), freed one step later
   (`DeferredRelease`) — no Python object churn in the loop.

## 3.4 The scheduler — zero-overhead scheduling (ZOS)

- **DP-wide step voting** (`scheduler.hpp:295-341`): at intervals (default every 70 decode steps, or 100 for
  ANY-vote), ranks allreduce their "want prefill" bit: ALL-vote requires every rank to want it, ANY-vote requires
  one; a second allreduce confirms someone actually scheduled, preventing infinite vote loops. **The vote uses a CPU
  (gloo) process group** so scheduling never touches NCCL.
- **Prefill** (scheduler.hpp:351-554): FIFO, per-rank budget `Σ seqlen_k ≤ 2³⁰`, chunked to
  `(max_num_batched_tokens − used) / cp_align` with `cp_align = cp_size·2` (mirror-CP alignment), never splitting an
  image; chunked seqs go back to the waiting-queue *front*.
- **Decode** (scheduler.hpp:559-660): **LCFS** — sort running by output length descending, schedule newest-completed
  first, preempt from the front when blocks run out (recompute-preempt or finish-preempt).
- **Optimistic KV accounting**: scheduling computes `seqlen_k = cached + inflight + new` *optimistically*; results
  are committed one step later and decode back-fills `cache.num_tokens` to only *accepted* draft tokens — "未被接受
  的 draft 不占 KV" (unaccepted drafts occupy no KV, scheduler.hpp:998).
- **Stale-metadata correction on GPU**: under ZOS the CPU's view lags one step, so `Worker._correct_seqlens_qk`
  (worker.py:191-245) ships only fresh rows' inputs and rebuilds matched rows on-device from last step's GPU-resident
  sampler outputs (`gather_input_ids_zos`, `compute_seqlens_k_zos`: `sk += q; if remap≥0: sk -= nextn; sk +=
  prev_num_accepted`). The D2H of corrected lengths is stream-ordered and awaited only when actually needed.

## 3.5 Prefill vs decode — what actually runs

**Prefill** (eager, no CUDA graphs):
- C++ `prepare_prompt_v4` builds *everything* per step: input ids, positions, n-gram token ids, `cu_seqlens_q/k`,
  **SWA load segments** (block-granular ring descriptors `[src_block, begin, end, dst]`), compressed-KV load segments
  per ratio, sparse-index bounds.
- **Varlen MTP prefill**: DFlash target-layer features are captured *inside* the main forward
  (`dflash_input` buffer) and written to the draft's KV by `DFlash.update_main_cache` — "no extra draft prefill".
- **SWA bounded replay (YOCO truncation)**: `mask` mode narrows the SWA visible window to the kept suffix;
  `compact` mode genuinely drops truncated query rows, while consumer layers still write full KV from the shared
  hidden (`_store_yoco_full_kv`). Constraint: `KEEP_TOKENS ≥ window + max_backtracking`. This is the code behind
  the README's "decoder SWA bounded replay: reduce decoder prefill work by replaying only a bounded suffix".

**Decode** (CUDA graphs, batch sizes stepped by 8):
- `seqlen_q = 1 + #drafts` per request (default 5 drafts, `DEEPINFER_USE_NEXTN_DECODE=5`); the *varlen split* per
  request is chosen by the confidence scheduler (§3.6).
- Main decode graph + a **separate DFlash draft graph**, captured after the main ones, sharing the memory pool; the
  draft broadcast, fixed-stride metadata build, draft layers, pool write and draft sampling replay as one unit.
- KV stores happen inside a fused kernel: `fused_norm_rope_hadamard_cast_store_kvcache` writes the SWA ring directly.

## 3.6 DSpark + confidence-scheduled verification — the signature idea

This is the most original scheduling idea in the collection. The DFlash drafter is a few extra decoder layers that
read the *main model's* hidden states at target layers (injected during the main forward — free draft context) and
produce draft tokens **plus a per-draft acceptance-probability prediction** (`ConfidenceHead`). Then:

1. **A global budget solver** (C++ `MTPVarlen::schedule`, `mtp_varlen.hpp:150-267`) decides, per step, *how many*
  total draft slots the batch gets (`best_bsz = total_q`): candidates (per-request cumulative confidence rates) are
  sorted, and the prefix maximizing `expected_verified_tokens / estimated_decode_ms` wins — using a **measured
  decode-performance curve** (`profile_decode_perf` at startup: 5 timed graph replays per batch size, trimmed mean)
  plus runtime-fitted slopes (`ForwardRuntimeEstimator`, two-level median over 5,000 samples).
2. **Per-request splits** use the *previous* round's rates (`seqlens_q[req] += 1` for the top `best_bsz − num_seqs`
   pairs) — with an explicit invariant: *whether draft i is verified may depend only on confidences of positions
   with ≥ its cumulative confidence* — scheduling decisions can't leak into acceptance semantics.
3. **ZOS twin**: the same greedy selection runs as a GPU kernel (`compute_seqlens_q_by_confidence_rates_tl`) when the
   batch is already on device.
4. **Verification** (`Sampler._verification`): rejection sampling against the draft distribution with weights
   `max(q − α·p_draft, 0)` (α = e^(−5e-5), error-bounded — proof in `tilelang_ops/cuda/common.py:3-20`), the
   accepted-prefix rule, `batch_confidence_error = Σ|accept_prob − confidence|` as a health metric.

**Design lesson:** speculation's cost is *batch geometry* (more rows = slower steps). DeepInfer treats draft count as
a per-step **knob solved from measured throughput curves** — budget allocation as an optimization problem, not a
constant.

## 3.7 The kernels — TileLang everywhere (verified inventory)

Custom kernels are written in **TileLang** (`@tilelang.jit`), dispatched by a single import switch
(`tilelang_ops/ops.py` → `cuda/` or `asc/` backend, identical interfaces), with PDL globally enabled
(`deep_gemm.set_pdl(True); tile_kernels.set_pdl(True)`) — every kernel calls `T.pdl_sync()` at entry and
`T.pdl_trigger()` before writes, so **every kernel's prologue overlaps its predecessor's epilogue**. The inventory:

- **Sampling**: `random_sampling_tl` — one CTA per row, **two-level fixed-point weighted sampling**: the probability
  row folds into BD lanes of fixed-point uint32 sums, one 64-bit uniform draw binary-searches the lane, then a lane
  cumsum locates the token. Deterministic and **batch-invariant by construction** (unit-tested: batched/permuted/
  singly identical). `fused_sample_tl` — one pass fusing LSE, temperature, stable top-p, stable top-k (radix-select
  over sortable float bits, no sort), log-softmax, sampling, and **speculative rejection sampling** in verify mode.
- **KV cache**: `store_kv_cache_tl` / `load_paged_kv_cache_tl` with three on-the-fly quantization formats —
  MXFP8 (E4M3, 512elem/32-per-scale UE8M0, token-interleaved data|scale, 528 B/token), FP4 sparse (E2M1, 288 B/token),
  index formats — plus `compress_and_update_state_*` kernels maintaining **fp32 compression rings** (what makes
  backtracking rollback possible), and `select_state_slice`/`load_state_to_cache` ring↔inference-layout copies.
- **Fused attention-input transform**: `fused_norm_rope_hadamard_cast_store_kvcache` — RMSNorm → partial RoPE →
  **128-dim Hadamard** (whitening before FP8/FP4 cast) → per-16/32/64/128-channel cast → direct paged-KV store,
  replacing ~5 elementwise launches per layer.
- **Metadata builders as kernels**: `prepare_v4_decode_metadata_tl` builds *all* decode metadata (positions, masks,
  context lens, slot mappings, compressed-token slots) in one launch — metadata on device, not host.
- **Vendored libs**: FlashMLA (sparse varlen prefill + fp8-KV decode MLA with `enable_batch_invariant`),
  DeepGEMM (fp8×fp4 grouped GEMMs, `fp8_fp4_mega_moe` fused MoE, deterministic mode), DeepEP (dispatch/combine with
  `defer_epilogue`, EPLB stats hooks), DeepSelect (indexer top-k), TileKernels (engram hash, per-token cast,
  `moe_topk_gate`).

**Design lesson:** DeepInfer's speed is not one big kernel — it is *launch-count discipline*: everything small
(norms, rope, casts, metadata, gathers) is fused into its neighbors, everything big is a vendored DeepSeek library,
and PDL stitches the seams.

## 3.8 Batch-invariance as a product feature

`DEEPINFER_BATCH_INVARIANT=1` (NVIDIA only) makes the *same prompt produce identical tokens in any batch composition*:

1. DeepGEMM + TileKernels deterministic modes (fixed split-K schedules);
2. FlashMLA decode with `enable_batch_invariant=True`;
3. the fused mega attention kernel *disabled* in favor of TileLang paths with **explicitly annotated reduction
   orders** ("bitwise alignment with the reference cross-entropy");
4. the MoE communicator disables multi-reduction combine;
5. one-CTA-per-row sampling kernels that are invariant by construction;
6. an end-to-end test: batch of 64 vs singly — identical tokens, logprobs, top-k.

**Deterministic sampling** adds `seq_seed` (uint64) per request: RNG streams keyed by `(seq_seed, sample_position)`
with namespace discipline (draft offsets 1000000007, per-step hashes ×10000019, `T.rng_init(seed, pos*3 + case)`).
The market for this: RL training loops and eval reproducibility, where batch-composition-dependent logits poison
gradients. basalt achieves the same via fixed reduction orders; DeepInfer productizes it behind a flag.

## 3.9 The model — DeepSeek-V4.1-Flash as a stack of ideas

MLA with **sparse index** (a `relu(q·k)·weights` indexer selects top-k blocks for MQA-style sparse attention),
**compressed KV** (ratio 1–2 low-rank compression rings, MXFP8/FP4 storage), **YOCO cross-layer sharing** (consumer
layers share one shared-hidden and regenerate compressed KV), **multi-head compact (HC)** residual trunks, **Engram**
n-gram hash embedding served over RDMA one-sided reads (`deep_ep.EngramBuffer`), **MoE** with `noaux_tc` sqrtsoftplus
gate, FP8×FP4 mega-fused MoE, EPLB with symmetric-memory expert shuffling, and **parallelism**: attention DP,
balanced mirror-CP (per-rank mirror copies + all-gather sessions), EP with expert alignment to DeepGEMM's
contiguous-layout requirements.

## 3.10 Integration surface and honest gaps

- `LLM(model, …).generate(prompts, sampling_params, multi_modal_data)`; `LLMEngine` reusable directly
  (`add_request`/`step`/`abort_request`/`flush_inflight_reqs`), sequence **forking** built in (benchmark prefix
  forking uses C++ `Scheduler.fork_seq`).
- Extension points: new model = registry entry + `load_model`; new kernel = `xxx_tl` in `tilelang_ops/{cuda,asc}` +
  interface wrapper + tests (auto-imported, collision-asserted); disaggregation = subclass `LLMEngine`, override the
  documented stubs.
- Gaps: PD transfer protocol absent (stubs only); Ascend lacks batch-invariance, FP32-scale KV, Engram offload,
  symm-mem EPLB; `SamplingParams.logprobs` accepted then discarded; various `TODO(NPU)`/`TODO(CPU)` markers
  (O(num_reqs) Python ops in the decode step being the honest one).

## 3.11 What to steal, ranked

1. **Confidence-scheduled verification** — draft count as a solved budget from measured throughput curves.
2. **ZOS: GPU-side stale-metadata correction** — fresh-rows-only shipping + on-device rebuild; optimistic KV with
   accepted-only backfill.
3. **Fused transform kernels with PDL everywhere** — launch-count discipline beats individual kernel speed.
4. **Batch-invariance checklist** — deterministic GEMM schedules + annotated reductions + invariant sampling + a test.
5. **Metadata-on-device** — build per-step metadata in kernels, never in Python.
6. **The C++ scheduler boundary** — batch formation in C++ with released GIL; Python keeps the loop.

---


# PART 4 — BitNet: THE 1.58-BIT TERNARY EDGE STACK

*Tree: `BitNet-main/BitNet-main` (~81 files, MIT). Microsoft's official **bitnet.cpp** inference framework for
BitNet b1.58 models (W1.58A8: ternary {-1,0,+1} weights, int8 activations).*

## 4.1 Purpose and specialty

BitNet inverts the usual quantization question. Everyone else asks "how much can I shrink *trained* weights before
quality breaks?" BitNet asks "what if the model is *born* 1.58-bit?" — trained with ternary weights — and then the
inference problem becomes: multiply **int8 activations by 2-bit packed ternary weights** as fast as silicon allows.
Claims: 1.37–5.07× ARM speedups (55–70% energy down), 2.37–6.17× x86 (72–82% energy down), "100B model on a single
CPU at 5–7 tok/s" (README.md:56).

Its specialty is **the packing/kernel frontier**: three kernel generations (I2_S integer MAD, TL1/TL2 lookup-table)
plus a CUDA dp4a path, all sharing one math: ternary weights packed 4-per-byte.

*One architectural fact matters most:* bitnet.cpp is **not an engine** — it is a fork-patch of llama.cpp
(`3rdparty/llama.cpp` submodule, not checked out in this snapshot) plus custom kernels injected through ggml's
`vec_dot` interface. The runtime, server, tokenizer, sampling and KV cache are llama.cpp's (Part 9); BitNet
contributes the multiply.

## 4.2 The model math (verified)

- **Weights, absmean quantization** (`utils/convert-hf-to-gguf-bitnet.py:1055-1060`):
  `s = 1/mean(|W|); Wq = clamp(round(W·s), -1, +1)/s` — ternary with one per-tensor scale. Applied to
  q/k/v/o/gate/up/down only; embeddings/norms stay F16/F32.
- **Activations, absmax** (`gpu/model.py:78-85`): `s = 127/max|x|; xq = round(x·s)` — true int8 into the kernel;
  dequant-scale folded at the end.
- **BitLinear layers** add SubLN norms after attention and after the `squared_relu(x1)·x3` gate
  (`gpu/model.py:119-197`), a BitNet-specific architecture detail.
- A 2B model: dim 2560, 30 layers, GQA 20:5 heads, vocab 128256 (`gpu/model.py:39-49`).

## 4.3 The three kernel generations (verified walkthroughs)

### I2_S — integer multiply-accumulate (`src/ggml-bitnet-mad.cpp`, 899 lines)

- **Packing**: 4 ternary codes per byte, 2 bits each, code map {-1→0, 0→1, +1→2}, block 128 (x86) / 64 (ARM),
  per-tensor f32 scale appended after the packed data (§ quantize_i2_s, lines 51-196).
- **GEMV** (`ggml_vec_dot_i2_i8_s_1x1`): per 32-byte vector → three shifts (`srli 2/4/6`) + `and 3` unpack 128 codes;
  4× `_mm256_maddubs_epi16` (u8×s8→s16, the only "MAD") against 128 int8 activations; widen-reduce `_mm256_madd_epi16`
  into int32. ARM twin uses `vdotq_s32` (SDOT) when `__ARM_FEATURE_DOTPROD`, else `vmlal_s8`.
- **The parallel-variants insight** (the "BitNet CPU Inference Optimization", `src/README.md`): weights are 2 bits,
  activations 8 bits — weight traffic is 4× smaller, so *reuse the unpacked weights across activation columns*
  (`Nx1` activation-parallel) or reuse activations across 4 weight rows (`1x4_32W`). Gains ~1.15–2.1× over the
  plain kernel. Tiling knobs (`ROW_BLOCK_SIZE`, `COL_BLOCK_SIZE`, `PARALLEL_SIZE`) are auto-tuned by
  `utils/tune_gemm_config.py`, which rewrites `gemm-config.h`, rebuilds and benches — a self-tuning loop.
- **Bandwidth model**: 2 bits/weight vs 1 byte/activation is why this beats dequant-to-FP16 GGUF paths on CPU.

### TL2 — x86 lookup-table kernels (`include/bitnet-lut-kernels.h`, generated)

T-MAC's idea, Microsoft-generated per model shape: **remove the multiply entirely.**

- At runtime, thread 0 quantizes activations (absmax→int8) and builds **LUTs**: for every 3 activations, a 16-entry
  int8 table of all ±a±b±c sums; for pairs, a 9-entry table. `three_lut_ctor`/`two_lut_ctor` (lines 100-262) build
  these with `_mm256_shuffle` gymnastics; workspace = 11 B/activation.
- The GEMM (`three_tbl_impl_*`) is then pure **`pshufb` table walks + `paddw`**: weight nibbles are LUT indices,
  sign bits are applied with the branchless negate trick
  `xor(add(v, sign_mask), sign_mask)` (lines 307-320) — zero multiplies in the hot loop.
- Weights are pre-permuted into three-part (triples) + two-part (pairs) regions with bit-packed sign words
  (`preprocess_weights_tl2`, converter lines 527-664); the C-side storage formula
  `(K-256)·M/3·5/8 + 256·M/2·4/8` matches the converter exactly (line 662 vs 1157).
- Dispatch is shape-hardcoded: `ggml_qgemm_lut` chains `if (m==3200 && k==8640)` … × batch {1,8,32,128,256,512}
  template instantiations. Shape coverage comes from codegen (`utils/codegen_tl2.py`) or preset kernels
  (`preset_kernels/<model>/`).

### TL1 — ARM NEON LUT kernels (preset, generated by `utils/codegen_tl1.py`)

Same LUT idea with `vqtbl1q_s8` lookups, pair-LUTs (9 entries per 2 activations), int16x8 accumulators widened to
int32, rescale at the end. GEMV-only (`ne[1] <= 1`, `src/ggml-bitnet-lut.cpp:52-58`); thread 0 builds the LUT, a
barrier, then all threads tile the rows.

### CUDA path (`gpu/`, Ampere)

`lop3.b32` magic-number unpack (4 i2 codes → 4 int8 in one LOP3, `bitnet_kernels.h:23-44`), weights pre-offset +2 so
the `__vsubss4` fixes the code map, then `__dp4a` int8 dots + warp-shuffle reduction; weights interleaved 16×32 to
coalesce memory (`pack_weight.py:17-72`). Interesting asymmetry *(verified)*: **prefill runs plain FP16 BitLinear,
decode runs the int2 kernel** (`gpu/generate.py:56-64`) — the same prefill-compute/decode-memory split as Part 1.1,
expressed as a flag flip.

## 4.4 The runtime is llama.cpp

`run_inference.py`/`run_inference_server.py` are 50-line subprocess wrappers around the fork's `llama-cli` /
`llama-server` (`-ngl 0` = all-CPU; server adds `-cb` for continuous batching). setup_env.py's flow:
download → convert (absmean + I2_S/TL1/TL2 packing, or llama-quantize to I2_S from F32 GGUF) → **codegen LUT
kernels for the model's shapes** (or copy preset kernels) → cmake with Clang ≥18 → done. The engine is
llama.cpp's; the conversion and kernels are BitNet's.

## 4.5 Lessons for an engine builder

1. **Bit-packing is a kernel design decision, not a storage decision**: the 4-per-byte layout, the code map, and the
   unpack shift pattern are chosen *together* with the SIMD instruction (maddubs / SDOT / pshufb / lop3+dp4a).
2. **LUTs beat MACs when values are ternary**: 2-bit indices × pshufb is the fastest possible CPU dot product;
   the cost is LUT construction per activation row (amortized across rows) and per-shape codegen.
3. **Amortize the unpack**: weight unpacking dominates; share it across columns (Nx1) or rows (1xN) — the same
   principle as basalt's group-by-expert staging.
4. **Per-shape codegen is viable**: hardcoding shapes (m,k) into generated kernels is how you squeeze a CPU; the
   price is a codegen + tuning pipeline (`codegen_tl*.py` + `tune_gemm_config.py` + preset kernels).
5. **The fork-patch pattern**: BitNet didn't write an engine; it injected kernels into ggml's dispatch. When your
   innovation is *the multiply*, hijack someone's graph. (llama.cpp's plugin points: `ggml_vec_dot_*`, extra tensor
   types, `ggml_bitnet_transform_tensor` at load.)

## 4.6 Honest gaps *(verified)*

The llama.cpp submodule is absent from this snapshot, so the glue (type registration, scale application, x86
`ggml_bitnet_mul_mat`) is declared but not visible; the ARM branch of `1x4_32W` is an empty `#elif`; two-part TL2
kernels can compile to deliberately empty loops when `two_k==0`; GPU dispatch is shape-hardcoded GEMV-only; some
Chinese comments remain in the MAD kernel (provenance: the parallel-kernel optimization work).

---


# PART 5 — Strata: THE MULTI-BACKEND CONSUMER ENGINE

*Tree: `Strata-main/Strata-main` v0.2.20, engine 0.1.66 (MIT). One C++ engine source tree compiled four ways —
CUDA (NVIDIA), HIP (AMD), SYCL/oneAPI (Intel, experimental), Metal (Apple) — wrapped in a Tauri desktop app, a
`strata` CLI, and a Python server. Serves a small set of huge MoE hybrid models (Qwen3.8-Flash-Next family,
Qwen3.6-35B-A3B, Hy4-Flash, Inkling 2 Mini).*

## 5.1 Purpose and specialty

Strata's defining idea, stated in `docs/DETAILS.md:1531-1551`: **memory-tiered expert execution** — VRAM holds
attention/DeltaNet mixers, shared weights, the head, the draft layer, the KV cache, and an *expert cache* filled
with the most-used experts; **all 24,576 routed experts live pinned in RAM** (computed in place on CPU when not
cached, while the GPU works on the cached ones); a 28.8 GB n-gram table lives on the SSD. Its tagline
("~700 experts per extra GB" — more VRAM matters more than a faster GPU, DETAILS.md:84-85) is the whole business
model.

Its specialty, proved by the tree: **one engine source, four GPU backends.** HIP builds compile the *same* CUDA
`.cu` files through a compat shim that macro-maps the CUDA runtime and — the clever part — pins a *logical
32-lane warp contract* inside AMD's 64-lane wavefronts: "every shuffle defaults to width 32 … `__ballot_sync`
returns the 32-bit mask of the caller's own half" (`platform/hip_compat/strata_hip.h:1-10`). Metal compiles the
same host sources unchanged against `metal_compat` CUDA-name headers, with runtime-compiled MSL kernels and
generated stubs for unported entry points ("each stops the engine with its name"). SYCL is a *separate* CMake
project that never edits upstream files — "the port is the content of this directory plus the tool that produced
it" (`sycl/CMakeLists.txt:8-12`).

**Relation to basalt:** Strata and basalt serve the *same model family* (Qwen3.8-Flash-Next) and share many ideas
(GDN/QSA hybrid layers, PLE n-gram tables, expert caches, MTP/DFlash-style drafters, GGUF, CPU expert pools,
windowed speculative verify). The difference is audience: basalt is one-maintainer, one-GPU-generation, max-speed;
Strata is a product — breadth over depth, env-var tunability (~200 `STRATA_*` switches with per-arch measured
defaults), desktop packaging, update channels.

## 5.2 The engines within the engine

Strata is really *five* engines sharing a kernel library and a serve protocol (`engine/cmake/strata_gpu_engine.cmake`):
- `strata` — Qwen3.8-Flash-Next (the flagship; geometry compile-time asserted: 2560 hidden, 48 layers, GDN + QSA
  every 4th layer, 24 heads/2 KV, head_dim 256, indexer top-k 2048, hc=4, 512 experts top-10, vocab 248,320 —
  `core/geometry.hpp:23-64`, alternate shapes via `-DSTRATA_GEOMETRY=<name>`);
- `strata-q36` — Qwen3.6-35B-A3B (plain pre-norm residual, GDN, dense attention split-K with LSE merge, 256 experts
  top-8);
- `strata-hy4` — Hy4-Flash (MLA/IndexPool, Engram, DFly2 drafter);
- `strata-inkling` — Inkling 2 Mini behind a **pluggable backend ABI** (`ink_backend.h:14 class InkBackend`) with
  the DSpark block-8/tree-16 recurrent Markov drafter;
- `strata-split-N` — all-card tensor/EP split.

## 5.3 The prefill engine (`src/prefill/prefill.cpp`, 645 KB)

- **Chunking**: `--prefill auto` = 8,192 tokens default (32,768 opt-in on capable GPUs) with a RAM guard stepping
  32K→16K→8K; on layer splits, `pipeline_chunk` picks chunks that keep both stages busy.
- **Per-layer sequence**: PLE n-gram block (rows staged into double buffers on a thread *ahead* of use) → embedding
  gather → QSA layers (indexer key append, rope, KV staging, block scoring + top-k — tensor-core or two-pass TF32
  scorer with bit-identical selection +5.2% throughput) → GDN layers (conv, then chunked tensor-core scan:
  `cumsum/kkt/fwd/wmma` kernels) → hyper-connections → **MoE**.
- **The MoE prefill dispatch**: router top-10 → hit/miss split → resident experts on GPU; *streamed* experts over
  PCIe into a staging **ring** (borrowed expert-cache slots; gfx12 rings 256/192/96 slots by chunk; copy queue
  depth 16, dropping experts no token routes to = 23% fewer streams); misses to the CPU pool. Four compute paths:
  fused int8 prompt-expert kernels (default on modern GPUs; `THREADS=512`, `cp.async` pipelined loads, per-format
  byte tables, 64-row activation tiles), MMQ (K-quants), FP16/hipBLASLt (dequant + GEMM), and NVFP4/MXFP8
  tensor-core paths on sm_120.
- **CPU share**: `STRATA_PREFILL_CPU_SHARE` (−28…−34% prompt time at 512 tokens, mean KL 0.004); the auto rule ties
  the chunk limit to measured PCIe time ("the limit is 3.4 × F tokens", DETAILS.md:1182) — the same physics as
  basalt's fixed 0.6 share, here auto-derived from link bandwidth.
- **KVA**: an opt-in approximate prompt read (positions below a frontier approximated in layers ≥ a split) —
  basalt has no equivalent; Strata accepts approximation for speed here.

## 5.4 The decode engine — the `Verifier` (`src/core/verify.cpp`, 357 KB)

One CUDA graph per verify-window width (T rows), LRU-evicted. Per layer inside the graph: router top-10 →
**hit/miss split with exact destination indexing** — resident experts run grouped GPU kernels ("four launches per
layer, not five per expert", `s2_expert_grouped.hpp:38-52`) with a `dst_index` device array so GPU hits land exactly
on the rows the CPU misses will occupy → misses ring the CPU pool doorbell (the same flat-batch epoch-CAS SPMC
pattern basalt uses) or fetch over PCIe (`--pcie-frac`, refined from measured pool rate) → QSA decode attention
(int8-KV IMMA split-K variants) or GDN step kernels (fused/megakernel/cluster variants) → hyper-connections → PLE
postops → head (GGUF-native GEMV or the **two-stage bit-plane head** `vhead_bitplane.cu`, the same proven-lossless
screen idea basalt ships, with an optional 50/50 P2P head split) → sampling (cluster greedy on sm_90+, Philox,
speculative rejection sampling under `STRATA_SPEC_PROB`, coupled/Gumbel variants) → commit.

**Decode budget** (DETAILS.md:60-63, UD-Q4_K_XL): of 34.3 ms/window — experts-in-VRAM 6.0, dense projections 7.2,
hyper-connections 4.0, router+shared 3.7, head 1.26, MTP draft 5.8 ms. "Decode runs at ~35-40% of that bound."

## 5.5 KV management — stream from RAM

- Formats: F16, **int8** (codes + FP16 scale per 64 → 12,672 B/token over the QSA layers), q4_0 *with a 256-point
  Hadamard rotation* (`fwht256_kernel`), and **k8v4** (int8 keys + rotated 4-bit values; 23% less KV for 2–5%
  slower prompts).
- **KV streaming** (`kv_stream.hpp:1-23`): the authoritative K/V lives in pinned device-mapped host memory; VRAM
  holds a page pool (1 page = 4 cells = one indexer block); a residency map + CLOCK sweep resolve blocks inside
  captured graphs. Writers always write the host copy and write VRAM only if resident — "so the slots never go
  stale and nothing needs invalidating — not after a rejected draft, not on a conversation-cache resume." This is a
  more radical design than basalt's elastic arena: *the cache of record is in RAM*, VRAM is a read-through cache.
  Measured: 50.9→62.6 tok/s at 262K context vs full-resident alternatives.

## 5.6 The drafter zoo

| Drafter | Mechanism | Notable numbers |
|---|---|---|
| MTP layer | the model's own MTP block, drafts ≤ `--spec 4`, `--spec-min-p` gate; per-stream norm, Q4 copies, **draft-vocab subsets** (`--draft-vocab`) | Russian 180→227.6 tok/s with a Cyrillic subset; Chinese *loses* so CJK keeps the default |
| Prompt lookup (suffix) | reply vs context matching, `--lookup-chain` extends MTP windows, `--lookup-max-t 12` wide windows (one graph per width) | code edits 6–11% faster; +11–18% on file-rewrite turns |
| DFlash2 | 5-layer block drafter reading the target's tapped residuals (taps at layers 5,15,25,35,45), deferred-context ring (2048 positions), ring-log rebuild from int8 codes (2.9 KB/position); a `DraftBandit` picks per-request drafter | kRows=8 (anchor + 7 masked rows) |
| DSpark (Inkling) | "Persistent 100% on-GPU block-8 / tree-16 recurrent Markov drafter (<0.35 ms)"; taps [5,23,41,48], 3 non-causal block-attention layers, 4-bit screening plane + radix top-K, 7-step Markov RNN head | claimed 9.5× on 12 GB GPUs |
| DFly2 (Hy4) | 5-layer latent drafter; reads the target's cached latents of layers 25+4d through an absorbed `kv_b_proj`, per-head sink attention, sigmoid confidence head | — |

Verification is always the target model with exact-match acceptance (or rejection sampling / coupled-Gumbel under
flags); penalties apply per-row inside windows "as if decoded one at a time".

## 5.7 The server and product surface

Python `ThreadingHTTPServer` (server.py, 572 KB + parts): OpenAI chat/completions + Responses, Anthropic messages
(+count-tokens, thinking budgets, tool search), MCP both directions, Prometheus metrics with **vLLM-compatible
names**, slots save/restore to session files, images API, OOM pacer, signed engine update feed
(`strata_control/signing.py`). SSE details worth copying: role chunk after the first data chunk, `ping` comments on
each `PP` progress line as keep-alives, reasoning streamed as `reasoning_content`/`thinking` blocks, tool calls
streamed name-then-args with extensive repair rules (DETAILS.md:553-583), usage with `cached_tokens`.

The engine⇄server protocol is line-based like basalt's: `GEN/GENI/BGEN/BSTOP/BCO/BYIELD/VRAM/SAVE/QUIT` in;
`READY/T/LP/PP/BT/DONE/BDONE/BADM/RESUME/ERR/FATAL` out — with a richer `DONE` line (accepted/offered drafts,
resume point, ram_hits, lookups, file_mb, read count, chunk stats).

## 5.8 Measured culture *(doc, DETAILS.md)*

Headline table (RTX 5070 12 GB): Q2_0 pack 87.3 tok/s output @1K; speculation yields **2.4–3.2 tokens/pass**.
Candidly-published reversals: route-tail-skip was on, measured (KL 0.0126, ×1.29 decode) and **reverted to off**;
`STRATA_ROUTE_PRIOR` auto-enable added then taken back. Known-broken opt-ins documented in-tree (`STRATA_STAGE_PIN`
left off with a corruption note). A GPU NaN guard costs 4.8 µs/window (0.009%) — the origin story (fp16 `inf*0` in
the MoE combine) is written out. This is the same measurement culture as basalt, applied to a product.

## 5.9 Lessons for an engine builder

1. **Compat-shim porting works**: one CUDA source tree → HIP (wave32-contract shim), Metal (CUDA-name headers +
   runtime MSL), SYCL (migrated copies, never editing upstream). Cost: stub files and experimental corners — but
   four backends from one codebase.
2. **RAM is the tier of record for KV** (Strata) *or* VRAM with a file/RAM overflow (basalt) — both work; pick by
   how much context you must hold and how much your users tolerate 2–5% slowdowns for 23% KV savings.
3. **Exact destination indexing** for hit/miss MoE splits (GPU hits write into rows the CPU misses will fill) is
   the trick that makes CPU+GPU cooperative expert compute race-free without a second pass.
4. **Per-architecture default tables** (~200 env switches × measured arch defaults) are how one engine serves
   everything from an MI50 to a 5090 without forking the tuning.
5. **Draft-vocab subsetting** is nearly free speed for known-language workloads — measured per language, and
   *documented when it loses*.

## 5.10 Honest gaps *(verified)*

Metal port ships generated stubs that stop the engine by name; SYCL is explicitly experimental (no vision, no
Qwen3.6, K-quant kernels "built, not run with these files"); NVFP4/MXFP8 tensor-core paths have absent-stub
fallbacks; Radeon 780M GPU resets with prefetch+adaptive tier "cause not found"; doc-comment drift (one stale
"48 GDN layers" sentence vs the authoritative 36+12); the DFlash2 acceptance methodology is "in the project's
internal notes", not the tree.

---


# PART 6 — airllm: THE LAYER-STREAMING TRICK

*Tree: `airllm-main/airllm-main`, package `air_llm/airllm`, v4.0.0, ~107 files, pure Python.*

## 6.1 Purpose and specialty

airllm answers the most extreme version of Q1 (§0.2): *what if VRAM holds almost none of the model?* Its claim:
"70B … on a single 4GB GPU card — without quantization, distillation, or pruning" (`README.md:9`), and the mechanism
in one sentence (`README.md:287`): keep **one layer on the GPU at a time**, so VRAM depends on the *layer's* size,
not the model's. A 2.8T MoE (Kimi K3) is claimed under 4 GB; DeepSeek-V3 (671B) ~12 GB.

Its specialty is therefore the **memory hierarchy taken to the limit**: disk (or even per-expert file slices) is the
weight store, and bandwidth is paid for with time. It is the negative control of this whole collection: every other
engine fights to *avoid* re-reading weights; airllm embraces it because the alternative (OOM) is worse than slow.

## 6.2 The core mechanism — hooks, not loops

The v1 design (a hand-written layer loop) was replaced by something more robust: **the real `transformers` model
runs, weights on the `meta` device** (zero memory), and airllm attaches forward hooks to every big module
(`airllm_base.py:59-66` class docstring):

- `layer_names` = `[embed] + model.layers.[0..N-1] + [norm, lm_head]` (airllm_base.py:203-205);
- `init_model` builds the model with `init_empty_weights` (accelerate), patches `.device`/`.dtype` properties,
  re-mixes `GenerationMixin` (airllm_base.py:297-403);
- `_install_streaming_hooks` (airllm_base.py:749-775) registers `_pre_hook`/`_post_hook` on each streamed module.

**The loop body is the hook pair** (verified code paths):

1. `_pre_hook` (airllm_base.py:889-904): take the module's state dict from the **prefetch future** (a 1-worker
   `ThreadPoolExecutor`, airllm_base.py:191) or load it now: whole-file `safetensors.torch.load_file(..., device="cpu")`
   (safetensor_model_persister.py:41-43) → `move_layer_to_device` per-parameter via accelerate.
2. The module's normal forward runs — full HF attention/MLP code, flash-attn if installed.
3. `_post_hook` (airllm_base.py:906-919): evict the module back to `meta` (or only the tensors *this hook moved*,
   tracked in `module._airllm_moved`, so tied embeddings and CPU-resident tables survive) and then `clean_memory()`:
   `gc.collect()` + `malloc_trim(0)` (ctypes) + `torch.cuda.empty_cache()` (utils.py:78-85) — after *every layer*.

KV cache is *not* streamed: the live `DynamicCache` stays on the GPU for the forward's duration; only weights are
transient. That's the whole trick: per-token cost = re-read all weights from disk, but VRAM = activations + KV +
one layer.

## 6.3 The variants that matter

- **Prefetching**: next module's disk load submitted in `_pre_hook` before the current compute; layers ≤2 GiB are
  pinned on the host; claimed +10% (airllm_base.py:73-75, 443-456; README.md:56). Disabled when compression is on.
- **Compression (airllm 2.0)**: during the one-time split, each tensor is quantized **NF4 blocksize=64** (4-bit) or
  **blockwise 8-bit blocksize=2048** with bitsandbytes, stored quantized in the shard (utils.py:486-505); at run time
  `uncompress_layer_state_dict` dequantizes **on the GPU** right after the shard lands (utils.py:104-132). Rationale
  is pure bandwidth: "the bottleneck is mainly at the disk loading" (README.md:167-169). Claimed 3× speed-up.
- **Pre-quantized checkpoints (v3/v4)**: FP8 and compressed-tensors MXFP4 (Kimi K3) go through `AutoHfQuantizer`,
  with packed payloads moved to GPU first and decompressed there ("MXFP4 moves 4× less data across PCIe",
  airllm_base.py:490-544); companion tensors (`_scale`, `_scale_inv`, `_packed`, …) never dtype-cast
  (airllm_base.py:632-649).
- **Per-expert streaming (MoE)**: experts get their own hooks; `load_layer_subset` (utils.py:431-441) uses
  `safetensors.safe_open` to read *individual tensors* — "a single MoE expert costs its own few MB rather than the
  whole ~16GB layer file"; for K3 a layer's experts are ~55 GB but a token touches ~1 GB (airllm_base.py:779-870).
- **CPU-resident mmap tables**: Flash-Next's n-gram PLE table (~102 GB) is a shared `torch.UntypedStorage.from_file`
  mmap wrapped in `MmapEmbedding` (utils.py:312-343) — an attribute, so `to('meta')` can never evict it.
- **macOS**: an MLX backend with the only remaining *manual* layer loop (instantiate block, load shard, run,
  `mx.eval(x)`, `del l; gc.collect()`, KV in a Python list — airllm_llama_mlx.py:289-364).

## 6.4 The engine loop as physics

Per token, airllm executes the full forward, so per-token bytes = all weights (÷4 if compressed). On NVMe (~5 GB/s)
a 140 GB model is ~28 s/token; with 4-bit compression ~7 s/token; this is why airllm's docs pitch it for "background
analysis" workloads, and why the collection's other engines exist. What airllm buys: the *only* engine here that
runs a 671B on a 12 GB card with **no custom kernels at all** — its speed ceiling is exactly the memory hierarchy
of Part 1.7, unmetered.

## 6.5 Integration surface and lessons

- API: `AutoModel.from_pretrained(hf_dir_or_name, compression='4bit', prefetching=True, …)` then standard
  `model.generate(...)` (auto_model.py:63-79). Architecture support = a name-map subclass; unknown architectures
  fall through to the generic base class *unchanged* — hooks don't care about the architecture.
- **Lesson 1 — the hook pattern**: weight streaming composes with any model implementation; no forward rewrite
  needed. This is the cheapest possible offload engine.
- **Lesson 2 — measure the eviction**: `clean_memory()` after every layer (gc + malloc_trim + empty_cache) is what
  makes VRAM predictable; it is also most of the reason it's slow.
- **Lesson 3 — quantize for the wire, not the math**: NF4/8-bit here are *transport* formats, dequantized on the GPU
  before use — the opposite trade from basalt/BitNet where the quantized form *is* the compute format.
- **Lesson 4 — per-expert `safe_open` slicing** is the bridge between airllm and basalt's tier 3 (file): same idea
  (read only the routed rows' bytes), different granularity (whole tensors vs engineered blobs).

## 6.6 Honest gaps *(verified)*

Legacy dead APIs in subclasses (`get_use_better_transformer` etc. no longer called), stub persister base methods,
monkey-patches for transformers 5.0 (airllm_base.py:35-55), a README example bug (`model.device` where `trainer` is
meant, README.md:373), and sibling `anima_100k/rlhf/training` dirs that are unrelated legacy projects. Disk cost =
full checkpoint for the split (`check_space`, utils.py:463-484). Batch size is effectively 1–2; nothing in the
streaming path batches.

---


# PART 7 — vLLM: THE REFERENCE ARCHITECTURE

*Tree: `vllm-main/vllm-main` (~9,800 files). The industry-default serving stack. Current V1 architecture:
ZMQ-multiprocess EngineCore, paged KV with hash-chained prefix caching, a scheduler that has abolished the
prefill/decode distinction, worker-side speculative decoding, and a CUDA-graph/compile stack with three graph modes.*

## 7.1 Purpose and specialty

vLLM's specialty is **architecture as a product**: every idea in this collection exists here in its most
general, pluggable form — paged KV (with per-backend layouts), prefix caching (hash-chained blocks), continuous
batching with chunked prefill, speculative decoding (a dozen drafters behind one interface), quantization (30+
schemes), MoE (Triton fused kernels + EP transports), and a compile pipeline (Dynamo → vLLM-Inductor → CUDA graphs).
Its cost is that generality: per-model fast paths are everywhere *pluggable* and nowhere *bespoke* — the exact
opposite of basalt/Strata's per-model hand-tuning.

## 7.2 The process architecture

```
AsyncLLM (async_llm.py)  ── ZMQ ──  EngineCoreProc.run_busy_loop (core.py:1801)
  InputProcessor                       └─ EngineCore.step (core.py:701):
  OutputProcessor                          1. scheduler.schedule()        → SchedulerOutput
  IncrementalDetokenizer                   2. model_executor.execute_model(non_block=True)  → future
  RequestOutputCollector                   3. scheduler.get_grammar_bitmask()
                                           4. model_executor.sample_tokens(grammar)  ← sampling split out
  ─────────────────────────────            5. scheduler.update_from_output()
MultiprocExecutor → WorkerProc → Worker → GPUModelRunner (per GPU process)
```

The decisive V1 design choices, verified:
- **The engine step is five async-ordered phases** (core.py:701-725): schedule → launch forward (non-blocking) →
  build grammar bitmask *while the forward runs* → sample → update. `step_with_batch_queue` overlaps further.
- **The scheduler's stated philosophy** (scheduler.py:704-713): *"There's no 'decoding phase' nor 'prefill phase' …
  each request just has num_computed_tokens and num_tokens_with_spec … assign tokens so num_computed_tokens catches
  up num_tokens_with_spec. This is general enough to cover chunked prefills, prefix caching, speculative decoding."*
  One uniform mechanism replaces the classic two-phase scheduler.
- **Memory is profiled, not guessed**: `Worker.determine_available_memory` runs `profile_run()` with dummy inputs at
  max batch, then estimates CUDA-graph memory, and *the remainder* becomes `num_gpu_blocks` (core.py:359).

## 7.3 Paged KV, V1 style (verified)

- **One backing allocation, many views**: every `KVCacheTensor` places all layers in one `int8` buffer; layer *l* of
  block *b* starts at `offset + l*layer_stride + b*block_stride`; groups may overlay the same bytes
  (worker/utils.py:596-642). Views are `torch.as_strided` 5-D `(layers, blocks, heads, tokens, bytes)`
  (kv_cache_interface.py:410). **Default manager block size is 64** (cache.py:185), but backends declare preferred
  *kernel* block sizes; a manager block may split into kernel blocks only for contiguous-page layouts.
- **Named layouts**: `LBNHC` (FlashInfer "NHD"), `LBHNC` ("HND"), etc., resolved per backend
  (attention/backends/utils.py:210-237).
- **The write path**: `reshape_and_cache` / `reshape_and_cache_flash` CUDA ops scatter new K/V into blocks by
  `slot_mapping` (with optional FP8 KV + scales, interleaved-V); a fused `fused_qknorm_rope_cache` does
  QK-norm + RoPE + cache-write in one kernel (`_custom_ops.py:2595-2650`).
- **Attention kernels**: the v0 CUDA `paged_attention_v1/v2` are **gone**; attention is FlashAttention (varlen,
  FA4 JIT wrapper with TMA-canonicalized strides, `flash_attn.py:1284`), FlashInfer (NHD/HND, KV-FP8 dequant), or
  Triton paged kernels adapted from LightLLM/sglang: prefill `_fwd_kernel` (block-table address math in
  `_paged_kv_cache_offsets`), two-stage flash-decoding (`_fwd_kernel_stage1` partials + `stage2` LSE reduce), and
  **verify kernels for speculative multi-query decode**.
- **Prefix caching**: `BlockHash = hash(parent_hash, tokens, extra_keys)` — a **chained hash per block**, with
  extra keys for LoRA/multimodal/cache-salt; `NONE_HASH` seeds the chain (fixed `"vllm-none-hash"` for crypto
  hashes = cross-process shareable, random for xxhash). Lookup returns the longest chain hit with the invariant
  "the last token is always recomputed" (`get_computed_blocks`, max hit = prompt − 1). A `BlockHashToBlockMap`
  maps hash → block; duplicates handled.
- **Copy-on-write for partial hits**: a partial block hit redirects to a private CoW block
  (`_apply_cow`), pairs drain into `SchedulerOutput.kv_cache_block_copies` and workers copy them; sources stay
  retained until the step fence (fences: `sched_step_seq`/`processed_step_seq`, `deferred_frees` drained only
  after).
- **Hybrid models**: `HybridKVCacheCoordinator` intersects per-group hits, using the full-attention group as the
  dense reference ("full attention is downward-closed…" #46453); per-manager types: FullAttention, RSWA,
  SlidingWindow (with bounded replay), CircularBuffer (ring, non-cacheable), Mamba (recurrent states, checkpointed
  prefix caching), CrossAttention, Sink-attention; a **null block** (id 0) substitutes for skipped positions.

## 7.4 The scheduler (verified walkthrough, scheduler.py:702-1816)

1. **Budgets**: `token_budget = max_num_scheduled_tokens`; draft slots reserved for spec tokens.
2. **Phase A — running requests**: per request, `num_new_tokens = num_tokens_with_spec + placeholders −
   num_computed_tokens`, capped by long-prefill threshold, budget, model len; **allocation failure = preemption**:
   pick a victim (priority policy: max `(priority, arrival_time)`; else `running[-1]`, the newest), re-enqueue
   PREEMPTED, retry.
3. **Phase B — waiting requests**: prefix-cache lookup (`get_computed_blocks` + KVConnector remote hits with
   sub-block tail handling to avoid CoW races), chunked prefill caps, **uniform spec-decode padding** ("Pad new
   decode requests to uniform spec decoding size to preserve full cudagraph for this step", :1350-1352), admission
   with watermark checks; KV-holding waiters drain first; async KV loads admitted only when free blocks cover
   in-flight reservations (deadlock guard).
4. **Output**: `SchedulerOutput` with new/running request data, spec tokens, **blocks to zero**, **CoW copies**,
   connector metadata; fences advance.

Preemption recovery: spec rejections roll back `num_computed_tokens` (update_from_output:2442-2463); deferred frees
drain only after the processing fence passes.

## 7.5 Speculative decoding — worker-side, pluggable

`vllm/v1/worker/gpu/spec_decode/` — a `SpeculatorConfig` registry (eagle/eagle3, mtp, ngram, draft_model, suffix,
dflash, dfly, dspark, …), base `BaseSpeculator.propose()`, EAGLE reading target hidden states, and a **Triton
n-gram drafter**: `_ngram_scan_kernel` loads the length-N suffix into registers and scans the sequence packing
`(n, pos)` into one score so "a single max yields longest-n, rightmost-pos". Verification is a Triton
**rejection sampler** (rejection_sampler_utils.py): per-vocab-block (8,192) local max/sumexp/argmax stats, running
`log_p = min(log_p + (target_lp − draft_lp), 0)`, greedy accept iff draft == target argmax, stochastic accept from
per-step seeds, resampling from residual mass, chunked to 1 GiB logit blocks. Scheduler accounting rolls back
rejected tokens; dynamic-K lookup for batch-size-dependent draft counts.

## 7.6 Sampling, quantization, MoE (verified pointers)

- **Sampler** (`v1/worker/gpu/sample/sampler.py`): logits processors (bias *adds*, penalties *scale* — they don't
  commute), then either FlashInfer's fused top-k/top-p sampling or **Gumbel sampling**: deterministic Gumbel-noise
  argmax with per-request seeds/positions (murmur3 RNG in Triton) — reproducible sampling as a first-class path.
  Penalties are one Triton kernel over a packed prompt bitmask.
- **Quantization** (`model_executor/layers/quantization/`): 30+ methods; W8A8-FP8's GEMM backend is itself
  pluggable (`ScaledMMLinearKernel`: CUTLASS / DeepGEMM / FlashInfer / Marlin / Triton …); W4A16 via
  **Machete** (CUTLASS-based, Hopper+) or **Marlin**; KV quant, input Hadamard (`input_hadamard.py`), modelopt
  NVFP4/MXFP8, compressed-tensors, online quant.
- **MoE**: `moe_align_block_size` (sort tokens by expert into padded blocks) + the Triton `fused_moe_kernel`
  (per-expert tile strides, fp8/int8/WNA16 variants, blockwise scales, TMA descriptor gather), autotuned per shape
  from JSON config caches; EP transports (DeepEP low-latency/high-throughput, FlashInfer NVLink two-sided, Mori,
  NIXL, MoE-EP); DeepGEMM megakernel path; EPLB.

## 7.7 CUDA graphs and compilation — the three modes

`CUDAGraphMode`: `NONE` / **`PIECEWISE`** (torch.compile splits the graph at attention ops — dynamic shapes live
only at the split) / **`FULL`** (whole step replayed from static buffers) / `FULL_AND_PIECEWISE`. Resolution takes
the *weakest* support among the model's attention backends (`min_cg_support`). Capture (`capture_model`): freeze GC
→ capture sizes (1,2,4,8…) → `lock_workspace()` ("A resize after capture frees the static cuda graph buffer").
Replay: "we don't need to pass the input tensors, because they are already copied to the CUDA graph input buffers"
(model_runner.py:2174). Custom ops bypass dispatch overhead in eager via `eager_bypass_custom_op` ("dispatch costs
several A-ops per call") — only Dynamo tracing goes through the dispatcher. The scheduler *pads decode batches to
uniform shape to stay in FULL graphs* — correctness shaped by performance.

## 7.8 Prefill vs decode — the code-grounded model

- **Decode** (B tokens, 1/req): GEMMs `[B,K]×[K,N]` intensity ~O(B) → memory-bound; attention reads the whole paged
  KV. Mitigations in-tree: CUDA graphs (launch overhead), continuous batching (keep B high), prefix caching (avoid
  KV traffic), speculation (amortize weight reads — but only if uniform-K padding keeps graphs valid), FP8 KV.
- **Prefill** (long Q-tiles): compute-bound; chunked prefill caps per-step prefill tokens so prefill interleaves
  with decode *in the same step* ("no decoding phase nor prefill phase"), with a hybrid Triton kernel
  (`chunked_prefill_paged_decode.py`).
- **The tie**: one physical KV pool serves both; paged blocks + `remove_skipped_blocks` shrink decode's traffic for
  SWA models; memory profiling reserves graphs/workspace *before* block capacity is fixed.

## 7.9 What to steal, ranked

1. **The unified scheduler equation** (`num_computed_tokens` catching up `num_tokens_with_spec`) — one mechanism
   covering chunked prefill, prefix caching, and speculation.
2. **Chained block hashing + CoW pairs + step fences** — prefix caching that survives concurrent mutation.
3. **Memory profiling → block capacity** — never configure KV by hand.
4. **PIECEWISE graphs** (compile-split at attention) — dynamic shapes without losing graph benefits.
5. **The KVConnector API** — P/D disaggregation and offload without forking the scheduler.
6. **`eager_bypass_custom_op`** — a 5-line pattern that removes dispatcher overhead from hot ops.
7. **Uniform-padding to preserve FULL graphs** — an example of the scheduler and the graph system co-designing.

## 7.10 Honest gaps *(verified)*

The Medusa drafter is gone; `api_server.py` is a deprecation shim; the v0 paged-attention CUDA kernels are deleted
(all attention is library-backed now — a dependency risk basalt/llama.cpp don't take); DP prefill balancing adds
throttling complexity; the scheduler file is 3,625 lines — the price of generality.

---


# PART 8 — SGLang: THE SCHEDULER REFERENCE

*Tree: `sglang-main/sglang-main` (recent `main`, heavily refactored — classic files split into packages; path names below
are from this exact checkout). Specialty: **RadixAttention** — prefix reuse as a first-class data structure — and a
**zero-overhead overlap scheduler** that hides CPU work behind GPU compute.*

## 8.1 Architecture — three processes

`Engine` declares the design (entrypoints/engine.py:266-278): **TokenizerManager**, **Scheduler** (subprocess), and
**DetokenizerManager** (subprocess), communicating by ZMQ over separate ports. The flow:

```
HTTP/OpenAI → GenerateReqInput → TokenizerManager.generate_request (tokenize)
  → ZMQ → Scheduler (queue → batch → KV/prefix match) → TpModelWorker
  → ModelRunner.forward (RadixAttention kernels) → SamplingPipeline
  → BatchTokenIDOutput → DetokenizerManager → ZMQ → TokenizerManager → SSE/JSON
```

The key files: `managers/tokenizer_manager.py:608` (async generate_request at :1067), `managers/scheduler.py`
(6,652 lines, class at :513), `managers/tp_worker.py:283`, `model_executor/model_runner.py:1914`,
`managers/detokenizer_manager.py:80`, `layers/radix_attention.py:60`.

## 8.2 RadixAttention — the data structure (verified walkthrough)

`mem_cache/radix_cache.py` (721 lines). A radix tree whose nodes map token prefixes to **KV pool indices**:

- `RadixKey` (:60-248): token ids + `extra_key` (LoRA/salt namespaces — identical token prefixes with different
  extra keys are *intentionally disjoint*), `is_bigram` (EAGLE: N tokens → N−1 bigrams sharing boundary tokens),
  `page_aligned()` truncation, and **`match_at()` with gallop+binary search** (:183-221) — "no per-token Python loop on
  long shared prefixes" — then rounds down to `page_size`.
- `TreeNode` (:251-279): `children` dict, `key`, `value` (KV indices), `lock_ref`, `last_access_time`, `hit_count`,
  per-page `hash_value`, `priority`; `evicted ⇔ value is None`; `__lt__` compares access time (LRU heap).
- `match_prefix` (:369-422): bigram view → page align → `_match_prefix_helper` → `MatchResult` with
  `device_prefix_len`, `last_device_node`, etc.; a lookup ending inside a stored segment **splits the node**
  (:669-673, `_split_node` :684-707) so the shared part stays shared.
- `_insert_cache` (:455-513): `kv_indices = req_to_token_pool.req_to_token[...]` → `RadixKey(...).page_aligned()` →
  insert with the request's priority → **frees duplicate pages** (`free_segment` :509-512) — this is the actual KV
  page sharing between requests. `checkpoint()` (:515-550) relocks the request to the new deepest node.
- `evict` (:559-587): heap over `evictable_leaves` keyed by a pluggable strategy; frees segments and records KV
  removal events; parent nodes become evictable when childless and unlocked. `inc_lock_ref`/`dec_lock_ref` maintain
  `evictable_size_`/`protected_size_` for admission accounting.
- Strategies (`mem_cache/evict_policy.py`): LRU, LFU, FIFO, MRU, FILO, Priority, **TLRU** (tail-optimized LRU),
  StateCost (recurrent-state cost), SLRU — chosen by `get_eviction_strategy` (utils.py:51). The base class
  `BasePrefixCache` (base_prefix_cache.py:481) is the pluggable interface; backends register via
  `register_radix_cache_backend` (registry.py:60): PureSWARadixCache, LMCache, HiCache/unified, FlexKV.

**Note:** in this tree "chunk cache" means `SparsePrefillChunkCache` (DSV4-only, `layers/attention/dsv4/`), caching
per-chunk gather metadata across layers — not a generic prefix cache.

## 8.3 The scheduler — overlap as a two-stream pipeline (verified)

`event_loop_normal()` (:2231-2264) is the simple serial loop: ingest → get batch → run → process result.
`event_loop_overlap()` (:2266-2336) is the fast path:

```
ingest → (process previous result early if needed) → get_next_batch → run_batch
       → result_queue.append((batch.copy(), result))     # process this one NEXT iteration
       → pop_and_process(previous result)
       → launch_batch_sample_if_needed(batch_result, batch)
```

Mechanics that make it "zero-overhead":
1. **Two streams**: `forward_stream` (model) vs `schedule_stream` (metadata/KV bookkeeping). `run_batch` enters
   `with forward_stream_ctx: forward_stream.wait_stream(schedule_stream)` (:5515-5516).
2. **One-batch-delayed result queue** (:2269/2315/2323) hides `process_batch_result` CPU work behind GPU compute.
3. **FutureMap** (`managers/overlap_utils.py:309`, `publish` :749): relays next iteration's input ids, seq lens and
   draft tokens through preallocated GPU buffers keyed by request pool index — **no `.item()` D2H sync**.
4. Pinned staging + `non_blocking=True` H2D; tensor lifetimes pinned for exactly 2 iterations in `batch_record_buf`
   (:1915/:5353-5374) instead of GC; deferred sampling on the forward stream after the next batch is scheduled
   (:5928-5954); minimal event fences (`_apply_war_barrier` :2207).
5. Correctness exceptions: early processing after prefill (TTFT) or grammar FSM sync (`should_process_last_batch_early` :2338).

**Batching policy** (`get_next_batch_to_run` :4386, `_get_new_batch_prefill_raw` :4633-5103): prefill first, decode
otherwise; priority queue reorder; token budget `chunked_prefill_size`/`max_prefill_tokens`; tile-based admission via
`extend_attention_block_m`; `PrefillAdder` (`schedule_policy.py:1077`) with `preempt_to_schedule`; **mixed prefill+decode
batches** when `is_mixed_chunk` and `check_decode_mem()` permit (:5064-5099). Decode retraction (`retract_decode`
:3030, `NewTokenRatioTracker`) reclaims KV when full.

## 8.4 The KV pool and allocator (verified)

- `ReqToTokenPool` (`memory_pool.py:382-518`): a `[size+1, max_context_len]` int32 table — row 0 is the CUDA-graph
  dummy; `req_generation` guards slot reuse; free-slot list.
- `MHATokenToKVPool` (:2282+): layout `"nhd"` (default) / `"hnd"` / `"vectorized_5d"`; **fused K+V allocation**
  (:2736-2755) so one paged kernel can access both; FP8 stored as uint8 (`index_put` unsupported for fp8_e5m2).
  Variants: FP4, MXFP8 (scales :4011), PageMajor, HybridLinear, K-only, sparse.
- `MLATokenToKVPool` (:4875+): latent `[rows, 1, kv_lora_rank+qk_rope_head_dim]` buffers (slot 0 padded).
- **New allocator package** (`mem_cache/allocator/`): `BaseTokenToKVPoolAllocator` (base.py:34) exposes
  `create_prefill_budget`, `check_decode_capacity`, `evict_to_free_tokens`; `TokenToKVPoolAllocator` (token.py:28,
  page=1) and **`PagedTokenToKVPoolAllocator`** (paged.py:132) with Triton `alloc_extend_kernel` /
  `alloc_decode_kernel` (FUSED + SWA + req_to_token write in one launch), plus SWA/Mamba/HiSparse allocators.

## 8.5 Attention backends & EAGLE

`layers/radix_attention.py:60` is a thin layer that delegates to `get_attn_backend().forward(...)`; registry
`attention_registry.py:44` offers FlashInfer (paged prefill + decode wrappers, :596-635), FlashAttention 3/4
(varlen prefill + kvcache decode), Triton (`extend_attention_fwd`/`decode_attention_fwd` + separate verify kernels),
TRT-LLM MLA (trtllm-gen decode, FlashInfer MLA prefill), FlashMLA, DSA/DSV4, and CPU/NPU backends. Page sizes 1/16/32/64
per backend (FlashMLA forces 64).

**Speculation** (`speculative/eagle_worker_v2.py`, 2,139 lines): `EagleDraftWorker.draft` (:739-830) →
`build_eagle_verify_input` → **`EAGLEWorkerV2.verify`** (:2290-2313) → target forward with `is_verify=True`, tree
masks (`TreeMaskMode.FULL_MASK/QLEN_ONLY/…`, eagle_utils.py:315-395), rejection/accept with bonus token
(eagle_utils.py:912-1362); the target's grammar mask is built *after* the target launch so host work overlaps
forward (`target_verify.py:74-76`); results published before draft extend so the fence sits at verify-end
(:1790). Draft KV pools/ring buffers and many captured graphs (draft, draft-extend, post-verify) ship in the tree.

## 8.6 CUDA graphs, sampling, MoE, parallelism (verified pointers)

- **Graph config** (`model_executor/cuda_graph_config.py`): decode defaults to `FULL`, prefill to `BREAKABLE` (CUDA).
  Capture sizes (`arg_groups/cuda_graph_hook.py:596-628`): `[1,2,4,8,12,16..256 step8,…]` — with speculation, finer
  small-batch buckets; prefill uses token-count buckets (4..32 step4 … 4608..max step512). Capture: 2 warmups +
  TP barrier, a shared graph memory pool with **GraphPoolPrecarve** (measure reserved peak, mint/frees a byte tensor
  to pack holes), `gc.freeze()`/`gc.disable()` during capture ("a collection can finalize a Triton kernel … invalidates
  the capture", base_cuda_graph_runner.py:46-72).
- **Sampling** (`layers/sampler.py:119`, `sampling/sampling_pipeline.py:38`): greedy via `sampler_argmax`, non-greedy
  fused softmax + `_sample_from_probs`, top-k/top-p/min-p + penalties, watermarking, TP token-id sync; captured greedy
  ids feed `graph_token_ids` into the pipeline.
- **MoE**: Triton `fused_experts` + autotuned configs, multiple runner backends (DeepGEMM, Marlin, FlashInfer TRT/CUTLASS,
  AITER, Ascend), DeepEP dispatchers, EPLB manager with global rebalance algorithms (`srt/eplb/`).
- **Parallelism** (`runtime_context.py`): `tp_size = attn_tp_size × attn_dp_size × attn_cp_size`, MoE EP/DP widths,
  DP attention with all-gather/reduce-scatter collectives, and **Two-Batch Overlap** (`batch_overlap/two_batch_overlap.py`)
  splitting each batch into two microbatches so DP all-gather of one overlaps compute of the other — only `tbo=true`
  shapes are captured in CUDA graphs (:357).

## 8.7 What to steal, ranked

1. **RadixAttention's node-split + lock-ref + page-aligned matching** — prefix sharing that is correct under concurrent
   requests, with pluggable eviction (TLRU!) and a clean `BasePrefixCache` interface.
2. **The overlap scheduler recipe** — two streams, delayed result queue, FutureMap GPU relay, 2-iteration ref pinning,
   deferred sampling — a concrete implementation of "zero CPU overhead" in ~7 mechanisms.
3. **Paged allocation as Triton kernels** (`alloc_extend`/`alloc_decode`) — metadata generation on device, not Python.
4. **GraphPoolPrecarve + gc.freeze** — capture reliability and memory efficiency.
5. **Fused K+V allocation with one paged kernel** — simpler attention plumbing.
6. **TBO** — a principled way to overlap DP communication with compute.

## 8.8 Honest gaps

The refactored tree moves classic paths (`TokenToKVPool` → `allocator/` package, no `tp_worker_overlap_thread.py`);
"chunk cache" no longer means generic prefix caching; the scheduler file is 6,652 lines; the "zero-overhead" phrase is
incidental — the user flag is `--disable-overlap-schedule`, and correctness depends on careful early-processing
exceptions. Line numbers drift on this actively-refactored branch.

---


# PART 9 — llama.cpp: THE GENERAL KERNEL LIBRARY

*Tree: `llama.cpp-master/llama.cpp-master` (~4,600 files). The universal backend: ggml tensor graphs, ~44 quantized
types, CPU/CUDA/Metal/Vulkan/SYCL/WebGPU backends, GGUF, and a slot-based HTTP server. Its specialty is the exact
opposite of basalt's: **generality achieved without giving up speed**, by moving the specialization into the kernel
library rather than the engine.*

## 9.1 Why "general but fast" works

The core trick: **the graph is backend-agnostic; the quant format is the contract; every backend implements the same
`vec_dot` per type.** There is no per-model fast path in llama.cpp — there is one `ggml_tensor`/`ggml_cgraph`
IR, one ttables of type traits, one type-specific dot kernel per backend, and a scheduler that assigns graph nodes to
backends and inserts copies. The generic layer pays only at graph-build time (DFS with a hash set), which is amortized
over 1,000s of tokens by graph reuse.

## 9.2 ggml internals (verified)

- `ggml_tensor` (ggml.h:519-551): `type`, `ne[4]`, `nb[4]` strides (`nb[0]=type_size; nb[1]=nb[0]*(ne[0]/blck_size)+padding`),
  `op`, `src[]`, a **view** (`view_src` + byte offset, no copy), and `extra` for backend data. `GGML_TYPE_COUNT=44`
  (ggml.h:264); new types append for backward compatibility.
- `ggml_cgraph` (ggml-impl.h:348-366): `nodes[]` (mutable), `leafs[]` (constant weights), `use_counts` (lifetime), a
  preallocated **hash set** whose reset is a `memset` of the bitset (ggml.c:6647-6649) — no hot-loop allocation.
- Graph build: `ggml_build_forward_expand` (ggml.c:7334) → DFS `ggml_visit_parents_graph` (ggml.c:7233-7299) places
  leaves/nodes, computes use counts, and always leaves the root tensor as the last node — the same graph serves
  inference and autograd.
- Execution: a **persistent threadpool** with atomic chunk claiming (`ggml-cpu.c:3447-3461, 1508`) and a work buffer
  allocated once from the compute plan; `n_threads_batch` vs `n_threads` selected per graph (`llama-context.cpp:3099`).
- Backend abstraction: four vtables — buffer-type, buffer, backend (`graph_compute` always async), device (`supports_op`,
  `buffer_from_host_ptr` for mmap), and registry (ggml-backend-impl.h:17-250). Registration is `#ifdef`-time plus
  dynamic loading (`ggml-backend-reg.cpp:115-259`).
- **Multi-backend scheduling** (`ggml-backend.cpp:1348-1612`): ops follow their weights' device except ROPE/FLASH_ATTN;
  assignments expand through adjacent nodes (skipping CPU), then copies are inserted at backend transitions; `op_offload`
  lets a higher-priority backend claim ops whose weights live on the host. Split mode defaults to **layer** split
  with `tensor_split` ratios. This is the cleanest model of heterogeneous execution in the collection.
- **Graph reuse** (`llama-context.cpp:1811-1884`): if topology parameters match (batch shape, output slice) the previous
  graph and scheduler splits are reused — only `set_inputs` per step; worst-case PP/TG graphs are pre-reserved at init
  (`:790-919`) "so buffers are only allocated once".

## 9.3 The quantization zoo (verified, byte-exact)

`ggml-common.h` holds every block struct with `static_assert`ed sizes; `QK_K = 256`, `K_SCALE_SIZE = 12`. The same
header is included by C, CUDA, Metal and SYCL via `GGML_COMMON_DECL_*` — one source of truth for all backends.

| Family | Types (bytes/block) | Dot kernel |
|---|---|---|
| Base | Q4_0 (18/32), Q4_1 (20), Q5_0 (22), Q5_1 (24), Q8_0 (34), Q8_1 (36) | `vec_dot_qX_q8_0`, activations → Q8_0 |
| K-quants | Q2_K (84), Q3_K (110), Q4_K (144), Q5_K (176), Q6_K (210), Q8_K (292) per 256 | `vec_dot_q4_K_q8_K` etc |
| IQ grids | IQ1_S (50), IQ2_XXS (66), IQ3_S (110), IQ4_NL (18), IQ4_XS (136), … | table-indexed `vec_dot_iq*_q8_K` |
| New FP | MXFP4 (17/32), NVFP4 (36/64, 4 E4M3 scales), TQ1/TQ2 ternary | dp4a / mma block-scaled |
| Activation | Q8_1 (36/32, `ds = (d, d·Σq)`), MMQ layouts D4/DS4/D2S6 | `quantize_q8_1` / `quantize_mmq_q8_1` |

Reference math (`ggml-quants.c`): Q4_0 `d = max/−8`, `(int8_t)(x·id+8.5)`, nibble packing (`:110-145`); `make_qx_quants`
(`:637-704`) is the central scale search with an RMSE pass over `is ∈ [−9,9]`; K-quants unpack 6-bit scales/mins via
`get_scale_min_k4` (`:889-896`); Q6_K recombines 4+2 bit values minus 32 (`:1949-1977`). CPU `vec_dot` kernels
(`ggml-cpu/quants.c:230-952`) dequantize *inside* the dot: e.g. Q4_0 accumulates two 16-lane integer sums per 32-block
and scales once; K-quants dequantize to `int8 aux8[256]` and accumulate 8 independent `int32` partials with per-16/32
scales, folding the min term through precomputed `bsums[16]` — the scale offset trick that keeps the dot in integer
domain. x86 AVX2/VNNI and ARM NEON/MMLA overrides live under `ggml-cpu/arch/*/quants.c`; `type_traits_cpu[]`
(`ggml-cpu.c:218-425`) links each type to `vec_dot`, its `vec_dot_type`, and `.nrows=2` on ARM MATMUL targets.

## 9.4 CUDA kernels — the dispatch (verified, exact thresholds)

`ggml_cuda_mul_mat` (`ggml-cuda.cu:2535-2597`) decides in this order: cuBLAS for non-F32/non-F32 cases → MMVF
(`ggml_cuda_should_use_mmvf`) → MMF → **MMVQ** (`should_use_mmvq`) → few-row MMQ → **MMQ** (`should_use_mmq`) →
cuBLAS fallback. `ne11` is the batch/token count:

- `MMVQ_MAX_BATCH_SIZE = 8` (mmvq.cuh:3), `MMQ_DP4A_MAX_BATCH_SIZE = 64` (mmq.cuh:10).
- Per-arch cutoffs (`mmvq.cu:327-420`): Ada (4090) Q2_K≤4, Q3_K≤6, others ≤8; **Blackwell** Q2_K/Q3_K/Q4_K≤5,
  Q5_K≤6, Q6_K≤7; Volta Q2_K≤4, Q3_K≤6…; Orin K-quants ≤1. Rationale: "k-quants cost more to decode and mvq
  redoes that per column, so MMQ wins sooner."
- **MMVQ kernel** `mul_mat_vec_q` (mmvq.cu:695-784): one block-group per output row, `VDR` = values-per-dot constants
  per type (vecdotq.cuh:109-1418: Q4_0 2/4 MMVQ/MMQ, Q4_K 2/8, Q8_0 2/8, NVFP4 4/8…); activations are quantized to
  Q8_1 by `quantize_q8_1` (quantize.cu:54-101: warp amax → `d=amax/127`, int8 codes, `ds=(d,d·Σq)`).
- **MMQ** (`mmq.cu:164`): shared tiles `I=256`, `J=8..128`, `MMQ_TILE_NE_K=32`, `MMQ_NWARPS=8`; dp4a (`mma.cuh:1074`,
  `m16n8k32 s8s8s32`) on pre-Turing, MMA tensor cores on Turing+ (`use_mma_data_layout`), with arch config headers
  for Ampere/Blackwell/CDNA/RDNA. `mma.cuh:1288/1295` has block-scaled MXFP4/NVFP4 `m16n8k64` PTX.
- **Flash attention** (`fattn.cu`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`): tile configs per (head_dim, ncols, arch),
  e.g. `CASE(128,128,8,256,2,64,64)` (fattn-tile.cuh:60) — 256 threads, 2 blocks/SM, 64-query batching; fp16 KQ with
  `HALF_MAX_HALF` instead of −INF to avoid NaNs (fattn-common.cuh:10); quantized-K/V dequant paths (`:201-354`).
- **Fusion passes**: RMS_NORM + MUL + ROPE + [VIEW + SET_ROWS] are combined in graph optimization
  (`ggml-cuda.cu:3501, 4199, 5243-5273`); MUL_MAT+MUL_MAT+GLU fused for MoE (`:2375-2532`). Each saves a full
  global-memory round trip.
- RoPE (`rope.cu`: norm/neox/multi + YaRN) and RMS-Norm (`norm.cu`) have dedicated kernels.

## 9.5 Prefill vs decode (verified)

- `n_batch` = max tokens per `llama_decode`, `n_ubatch` = max tokens per graph evaluation (llama-context.cpp:341-345).
- The batch allocator (`llama-batch.cpp:631-960`) splits into **rectangular** ubatches (`tokens × sequences`), with
  `split_simple` (one stream), `split_equal` (unified multi-sequence prefill), `split_seq` (embeddings). KV slot
  planning (`llama-kv-cache.cpp:738-849`) saves/restores cell state until all ubatches fit.
- Decode: `n_tokens=1` → MMVQ path (memory-bound, graph reused, one graph for every step). Prefill: `ne11>8` → MMQ/cuBLAS
  (compute-bound). The **server** (`tools/server/server-context.cpp:3500+`) implements continuous batching:
  `can_batch_with` (`:544`), prompt-batching loop with `n_batch` cap (`:3938-3994`), slot scheduler (`server-slot-sched.cpp:301-422`).
- **Speculation** (`common/speculative.cpp`): a pluggable `common_speculative_impl` with virtual `draft()`/`accept()`,
  nine drafters (simple, eagle3, mtp, dflash, dspark, dflash2, lilcorr, ngram…), rejection sampling in
  `common/sampling.cpp:744-838` (`p/q` accept rule, residual redistribution). This is the same mechanism every other
  engine implements; llama.cpp wraps it in a sampler-chain interface.
- **Sampler chain**: `llama_sampler_chain_apply` applies each sampler in order (grammar → top_k → top_p → min_p →
  temp → penalties → pick); a backend sampler short-circuits later chain entries (`llama-sampler.cpp:682-702`).

## 9.6 GGUF and mmap (verified)

`GGUF_MAGIC="GGUF"`, version 3, alignment 32 (`gguf.h:41-46`); `gguf_context` holds KV pairs + tensor infos
(name/shape/type/offset) + a data offset (gguf.cpp:219-229). **Zero-copy loading**: `llama-mmap.cpp` uses `mmap(MAP_SHARED)`
+ `fadvise(SEQUENTIAL)` + `MAP_POPULATE` when prefetching (`:704-755`); `llama_model_loader` points tensors directly
into the mapping via `ggml_backend_tensor_alloc(buf_mmap, cur, data)` (`llama-model-loader.cpp:1796-1825`), with a 4 GiB
lazy-loading threshold. This is why startup is instant and why RAM can back a model larger than VRAM.

## 9.7 The chain of custody from this repo to the others

- **basalt** MIT-adapts llama.cpp's MMQ (`src/prefill/mmq/`, commit 3cf03257 pinned in comments), reads GGUF types
  natively, and its CPU expert pool uses ggml's `vec_dot` + `vec_dot_type` contract. Basalt's `NVFP4_PLANES` and
  `s_gemv` are "what llama.cpp's formats look like when you rewrite the kernels for one GPU".
- **BitNet** is a fork patch of llama.cpp's ggml: adds I2_S/TL1/TL2 types and `ggml_vec_dot_i2_i8_s_*`.
- **airllm** runs the *real* transformers model, not llama.cpp, but its transport quantization mirrors ggml's
  weight-only philosophy.
- **Strata/vLLM/SGLang** share the *ideas* (paged KV, quantization names, GQA attention kernels) but implement them
  independently.

## 9.8 What to steal (ranked)

1. The **`ggml_tensor` + `ggml_cgraph` + backend-vtable** trio — the cleanest "generic graph over many devices" design.
2. The **graph reuse + pre-reservation** discipline: build once per topology, only `set_inputs` per step.
3. The **fused dequant-dot** + scale-offset trick (Q8_K bsums, Q8_1 `ds`) — the root of fast quantized inference.
4. The **VDR/tile constants and arch-tuned MMVQ→MMQ thresholds in one place** (`mmvq.cu:327+`, `mmq.cu:395+`) — a
   dispatch table, not scattered per-model ifs.
5. **Fusion passes** at graph level (RMS+MUL+ROPE, MULMUL+GLU).
6. **GGUF + mmap zero-copy** — instant load, demand-paged weights.
7. The rectangular **unified batch allocator** for continuous batching.

## 9.9 Honest limits

Single-tenant semantics (no prefix sharing across requests — the server has slots but no radix tree); the set of
quant types is huge and each needs a kernel per backend (maintenance cost); graph reuse is keyed on topology
parameters, so unusual batch shapes can trigger rebuilds; MMVQ/MMQ thresholds are hardcoded per arch (a new GPU
needs new constants).

---


# PART 10 — COMPARATIVE KERNEL ENGINEERING

This is the kernel-by-kernel part. Where a kernel family exists in several repos, it is compared; where one engine's
implementation is uniquely rich, it is walked in detail. All launch configs below are from the source.

## 10.1 The two regimes: one table to rule them all

| | **Decode** (batch 1–8 rows) | **Prefill** (hundreds–thousands of rows) |
|---|---|---|
| Bottleneck | memory bandwidth | tensor-core throughput |
| GEMM shape | `[T,d]×[d,d]`, T≤16 | `[N,d]×[d,d]`, N≫ |
| basalts' kernel | `s_gemv`/`native_mmvq`/`dense_tc`/`window_gemm` (`T≤16`) | `src/prefill/mmq/` + `fp4_dense`/`fp8_gemm`/`q8_gemm` (TMA) |
| llama.cpp | `mul_mat_vec_q` (mmvq) | `mul_mat_q` (MMQ) |
| vLLM/SGLang | FlashInfer decode / Triton 2-stage | FA varlen / FlashInfer prefill |
| DeepInfer | DeepGEMM + FlashMLA decode graphs | eager varlen + DeepGEMM |
| BitNet | I2_S 1×1 / TL1/TL2 GEMV | FP16 BitLinear / LUT GEMM |
| Key trick | dequant-in-register, one-thread-per-row, PDL chain | A dequant to mma fragments, TMA + warp specialization |

## 10.2 Quantized GEMV — the decode kernel family (basalt, verified walkthrough)

**The S-family** (`src/models/qwen4exp/kernels/s_gemv.cu`): one thread per output row, FP32 accumulation, no shared
memory or vector loads. Templated on **code width** (2/4/8 bits) with per-tensor *runtime* attributes (code bias,
group size, codebook, offset) because the manifest supplies them per tensor; the activation contract is a property of
the tensor: code_bits=2 → Q8_0 (`s2_gemv_q8`), others → Q8_K (`s_gemv_q8k_split`, 292-byte/256-element blocks).
Two measured lessons: `__constant__` codebooks are ~2× slower than the whole kernel on divergent reads → copy to
shared; and ggml's Q8_K stride lets a ggml-quantized buffer pass straight in.

**Native MMVQ** (`native_mmvq.cu`): ggml-type decode GEMV with Q8_1 activations; the Q8-planes variant
(`q8p_mma_body`, L2383-2486) uses int8 MMA for `n_out≥65536 && ncols≥4` or `n_out≥4096 && ncols≥7` — the GEMV→GEMM
threshold made explicit.

**Dense tensor-core GEMV as GEMM** (`dense_tc.cu`): `mma.sync s32.s8.s8.s32 k32`, 16-row tiles, 512-value chunks,
a persistent grid with a ring of shared slots fed by `cp.async` (or TMA+mbarrier in `dense_tc_tile_block`); handles
Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ3_S/Q3_K/Q2_0 in one template. Each warp owns an m-tile and a half-superblock.

**Head kernels** — the vocabulary projection (248,320 rows) is where decode spends ~1.26 ms in Strata's budget:
- `q6k_head.cu`: Q6_K weights (210 B/block), Q8_1 activations, DP4A, `VT=4`, `WPB=8`, `BPR=10`, 256 threads; keeps a
  running `(max, first row, Σexp)` for an exact top-1 softmax; a 2-bit proxy pre-screen rescues top-64
  (`q6k_vrescore_kernel`) — the same *approximate-then-exact* pattern as §2.15's two-stage head.
- `q80_vhead.cu`: Q8_0 weights, DP4A, a 1024-bin logit histogram screen (`q80p_screen_kernel`) + list/merge for the
  top rows, and a two-GPU head split via mapped host link words. Both have parity tests proving screen == exact.

## 10.3 The window GEMM — row invariance made hardware (basalt, verified)

`window_gemm.hpp` (contract, §2.8b) + `window_gemm.cuh`: `wgemm_kernel` uses `mma m16n8k16` bf16 with the window's
rows as the mma **columns** — a column's sums never meet another column's; split-K partials go to a workspace and a
`ticket`-holding last block reduces them in slice order. The NVFP4 path (CH=256, ST=4 shared stages, RS=64/32, NT=8,
grid ≤ one wave) converts E2M1 codes to bf16x2 in registers (`e2m1x8_bf16x2_scaled`) on the fly; weights stream
through `cp.async` stages issued *before* `pdl_wait`. SwiGLU fuses gate+up and re-packs the result as activation rows.

**Critical design rule from the header**: a row's reduction order depends *only on matrix shapes*, never on T or on
neighboring rows. That is what makes the speculative/batched window numerically identical to plain decode.

## 10.4 NVFP4 — three different implementations in one repo (basalt, verified)

1. **Prefill MMQ** (`mmq_load_tiles.cuh:592`): unpack FP4 nibbles via a 16-entry table to int8 fragments, with a
   per-16 UE4M3 scale slot; int8 MMA (`mma.sync.m16n8k32.s8.s8.s32`), dequant-exactly after MMA
   (`mmq_vec_dot.cuh`): `sum += C·dA·dB` in FP32.
2. **Decode window GEMM** (`window_gemm.cuh:277`): E2M1 → bf16x2 → **bf16 mma** (no native FP4 MMA — the file notes
   "builds for sm_120 without the FP4 converts"), software E2M1 rounding for Q8→NVFP4 plane conversion.
3. **TMA prefill GEMM** (`fp4_dense.cu`): block-scaled `m16n8k64` MMA with a true `cp.async.bulk.tensor.2d` +
   `mbarrier` full/empty pipeline, a producer warpgroup + 8 consumer warps via `setmaxnreg` — the Blackwell
   warp-specialized path used for large chunks. `fp8_gemm.cu`/`q8_gemm.cu` add 2-CTA/SM TMA paths with int8 MMA
   (64×128 tiles).

**Lesson:** the same quantized format needs *different kernel structures* per regime; don't force one kernel to
cover decode, verify and prefill.

## 10.5 The MMQ tensor-core GEMM (basalt/llama.cpp lineage, verified)

`src/prefill/mmq/` is MIT-adapted from llama.cpp (commit 3cf03257). A = activations as Q8_1 (`block_q8_1_mmq`:
128 int8 codes + 4 scales, layouts D4/DS4/D2S6); B = weights dequantized into int8 MMA fragments. `mul_mat_q_process_tile`
loads weight tiles (dequant to int8+scales in shared) and copies activation q8_1 blocks raw; each 256-value iteration
does two 32-K dot products via `vec_dot`, with `ldmatrix` fragment loads. Stream-K: each block owns a K range,
non-final tiles go to `dst`, the last tile to `tmp_fixup`, and `mul_mat_q_stream_k_fixup` reduces partials —
blocks `nsm` when tile efficiency <90% else `ntiles`. Per-type instance TUs (`mmq_q6_k.cu`, `mmq_nvfp4.cu`, …) keep
compile times sane. Parity tests: `prefill_mmq_nvfp4_test.cpp`, `prefill_mmq_kq_test.cpp`.

## 10.6 QSA — query-sparse attention, end to end (basalt, verified)

Qwen3.8-Flash-Next's attention is unusual: 24 query heads, 2 KV heads, head_dim 256, 4 indexer heads, idx_dim 128,
**index block r=4**, top-k **2,048** cells, page size 4; KV in FP16 paged, **indexer keys in FP32** (pooled mean of 4
raw keys + RMSNorm + NeOX rope). The pipeline:

1. `indexer_key_append_kernel` (qsa.cu:155): **one block, 128 threads** (one per idx dim), smem 128×8 B. Keeps a 3-row
   tail; on every 4th token pools `m=(tail[0..2]+raw[0..])/4` in **double** (`__dadd_rn/…`) and applies norm+rope
   *inside the kernel* — bit-exactness against the Python f64 reference required doubles (single precision moved
   `ss` from 121.82236343 to 121.82236480, caught by a bit-exact assert).
2. `qsa_index_kernel` (qsa.cu:249): one warp per indexer head, one block per pooled row; `score[j] = bias[cb] + Σ_h
   ReLU(dot(pooled[cb], q_idx[h]))`, mapped to cells `b·r..b·r+3`; incomplete tail gets `+1e9`.
3. `topk_kernel` (`topk_512`, qsa.cu:307): **one block, 256 threads**, no scratch — finds the width-th largest 32-bit
   order key by 32 monotone binary-lifting passes `count(key ≥ cand) ≥ width`, then emits `>thr` plus first
   `==thr` cells in ascending index order — exactly numpy's `(score desc, index asc)` tie rule. Long-context variants
   in `qsa_select.cu`: register-held keys (`block_topk_reg_kernel<PER=33>`, 1024 threads), wide re-read, and
   sm≥90 thread-block-cluster top-k. The **tensor-core scorer** (`block_scores_tc_kernel`) uses 3× TF32 MMA per K
   slice; it is explicitly *not bitwise* with the SIMT path (near-ties select differently).
4. Attention on the selected cells: `qsa_decode_attn.cu::attn_chunk_kernel` (CHUNK=64, 256 threads, FP16/INT8/Q4_0/
   k8v4 via `load8`), `qsa_prompt_attn.cu` (m16n8k16 fp16 MMA + online softmax), `qsa_dec_fused.cu` (norm+rope+INT8
   append fused). INT8 KV = int8 codes + fp16 scale per 32 values.

**CUDA-graph constraint**: all per-token counts (pos, n_kv, n_bid, width) live in a 4-int32 device *step buffer*
(qsa.hpp:153-165). Without it a captured graph freezes `pos` and "writes EVERY token to position 0 … attention over
a single cell for the whole sequence — a symptom that would be blamed on the KV cache" (qsa.hpp:26-55). This is the
clearest statement in the collection of the CUDA-graph data-vs-argument rule.

## 10.7 GDN — gated delta net recurrence, three implementations (basalt, verified)

The recurrence (`gdn.hpp:19-30`): `dec=exp(gate); st=state·dec; sk=st·k; d=(v−sk)·beta; st+=k·d; o=st·q`. Every line
is column-local → **one thread owns a column end-to-end, no barriers**. State layout deliberately `(S, h_v, S)` (j
fastest) for coalescing. Three variants:

- **Per-token decode** (`gdn.cu`): `gdn_step_kernel` grid `(4,48)`, 32 threads, 1 head/block; `gdn_conv_kernel` (4-tap
  + slide), `gdn_l2_kernel` uses **double** accumulation to match the Python f64 reference, `gdn_out_norm_kernel`
  uses sigmoid(z) (not SiLU). `native_gdn.cu`: one warp per (head,column), 4 state rows in registers.
- **Chunked prompt scan** (`gdn_prompt.cu`): CK=16 tokens/chunk, DV=64 columns, a **delta-rule chunk scan** — build
  `(I+L)⁻¹·diag(beta)` by forward substitution, then carry FP32 state across chunks via TF32/BF16 MMA:
  `pred=K·S, hist=Q·S, R=V−prefix·K·S, Delta=solve·R, out=prefix·Q·S+mqk·Delta, S=decay·S+Kᵀ·suffix·Delta`.
  cp.async + ldmatrix + mma_bf16; parity-tested against a reference.
- **Window/verify** (`gdn_window.cu`): a **cluster of 4 CTAs per value head** (`__cluster_dims__(4,1,1)`,
  `__launch_bounds__(128)`), distributing state columns through distributed shared memory
  (`cluster->map_shared_rank`) for MAXT∈{2,4,8,16}. `gdn_commit.cu` commits each head's state on bounded spin-waits.

## 10.8 MoE dispatch kernels — grouped vs per-expert

- **basalt `s2_expert_grouped.cu`** (verified): GPU groups `(token,expert)` entries by distinct expert; grouped gate/up
  and down kernels, 256 threads, one warp/row; the S2 (2-bit, fp16 scale/64) arithmetic is rewritten
  `Σ(c−1)·d_w·x·d_x = d_w·d_x(Σ c·x̂ − Σ x̂)` into **two dp4a sums**; group activation staging in shared; parity is
  to float rounding (sum order differs from CPU).
- **basalt router** (`router_top10.cu`): one block/token, 512 threads, exact fmax tree, exponentials once, a single
  thread's ascending-order double sum, and **k passes of block argmax** (5,120 compares vs 262,144) with ties by
  lowest index; 2⁻¹⁴ clamp on renorm — every choice there serves determinism.
- **DeepInfer**: DeepGEMM grouped FP8×FP4 GEMMs + `fp8_fp4_mega_moe`, DeepEP dispatch/combine with `defer_epilogue`,
  EPLB shuffling over symmetric memory, `moe_topk_gate` from TileKernels (Part 3.7).
- **vLLM**: `moe_align_block_size` sorts tokens by expert into padded blocks, then Triton `fused_moe_kernel` grouped
  GEMM (per-expert tile strides, fp8/int8/WNA16 variants, blockwise scales, TMA A-gather); autotuned per shape.
- **Strata**: `s2_expert_grouped.cu` is shared with basalt (same lineage), and `moe_fused_iq.cu` (512 threads,
  cp.async) is the fused int8 prompt path — "four launches per layer, not five per expert".

## 10.9 Attention kernels — a family comparison

| Engine | Decode kernel | Prefill kernel | Quant KV | Distinctive |
|---|---|---|---|---|
| basalt | `qsa_decode_attn.cu` chunked partial+merge; `gqa_attn.cu` `decode_mma_kernel` (fp16 mma, 64 splits, online softmax); GDN step | `qsa_prompt_attn.cu` fp16 mma; `gqa_attn.cu` `prompt_f16_kernel`/`prompt_i8_kernel` (int8 mma16832_s8) | FP16/INT8(scale/32)/Q4_0/k8v4 | selected-cell sparse attention (top-2048 of n_kv) |
| vLLM | FlashInfer / FlashMLA / Triton 2-stage (partial+LSE) | FA varlen (`cu_seqlens_q`, block table, TMA strides) / FlashInfer / Triton `_fwd_kernel` | FP8 KV (per backend) | one KV pool, per-backend layouts, paged block tables |
| SGLang | FlashInfer paged decode / Triton `decode_attention_fwd` (split-K) / TRT-LLM MLA gen | FA3/FA4 varlen / FlashInfer extend / Triton `extend_attention_fwd` | FP8, FP4(MX), MLA latent | RadixAttention shares *pages* across requests; dedicated Triton verify kernels |
| DeepInfer | FlashMLA `decode_mla_mqa_sparse` (fp8 KV, sparse topk indices, `enable_batch_invariant`) | varlen sparse prefill + sparse index (`relu(q·k)·weights` top-k) | MXFP8 (528 B) / FP4 (288 B) | MLA latent + compressed KV + YOCO sharing |
| Strata | QSA decode IMMA split-K, GDN step | QSA prompt + GDN chunked tensor-core scan | int8/q4_0(Hadamard)/k8v4 | KV of record in RAM with CLOCK-sweep VRAM pages |
| BitNet | (FP16 BitLinear path) | xformers `fmha.flash` | padded KV FP16 | specialization is the *weight* kernel, not attention |

## 10.10 Kernel design rules the codebase consensus proves

1. **One thread/warp per output row is the decode default**; tensor cores only when rows ≥8–16.
2. **Dequantize in registers, accumulate in FP32; apply group scales after the dot, exactly once.**
3. **Deterministic reductions**: fixed split order, tickets instead of atomics, ascending tie-breaks, double
   accumulation where a Python f64 reference exists. Bit-exactness where the value is an index/key, float-rounding
   parity where the sum order differs — each kernel states which.
4. **Fuse until the barrier**: SwiGLU in the GEMM epilogue, RMS into activation packing, norm+rope+Hadamard+cast+KV-store
   in DeepInfer's mega-kernel, conv+L2+ab+step+norm in basalt's verify kernels.
5. **CUDA graphs constrain data, not arguments**: per-step scalars into device buffers (basalt's QSA step buffer,
   vLLM's static input buffers), PDL to stage weights early, clusters only where Blackwell supports them.
6. **Parity tests are kernel documentation**: basalt ships ~40 `*_parity.cpp` files; every fusion has an oracle — the
   test says what "correct" means more precisely than the comment does.

*(SGLang's and llama.cpp's specific kernel implementations are covered in Parts 8 and 9 respectively; their comparisons
are folded into the tables above.)*


# PART 10A — vLLM & llama.cpp: KERNEL DEEP DIVE

*This chapter locks in on the two generalist engines. Both are "fast without knowing your model" — but they are built
in opposite ways. llama.cpp writes every kernel by hand in C++/CUDA around **one quantization contract**; vLLM
assembles kernels from Triton, vendor libraries and a large C++/CUDA extension around **one scheduler/data contract**.
Everything below was read directly in source.*

## 10A.1 The structural contrast

| | llama.cpp (ggml) | vLLM V1 |
|---|---|---|
| Kernel unit | one `vec_dot` per quant type per backend, plus fused elementwise graphs | Triton `@triton.jit` kernels + CUTLASS/FlashInfer/FlashAttention + ~100 C++ kernels in `csrc/` |
| Specialization axis | **the tensor type** (44 ggml types), compiled per type into instance TUs | **the batch/toolchain/arch**, split by instantiation axis (head size, dtype, block size) |
| Copy pattern | graph scheduler inserts copies at backend boundaries; weights stay quantized | KV block tables + `reshape_and_cache`; weights pre-packed per quantization method |
| Anti-launch-overhead | graph reuse + fusion passes + PDL (`ggml_cuda_pdl_sync`) | 3 CUDA-graph modes + `eager_bypass_custom_op` + delayed sampling |
| Source of truth | `ggml-common.h` block structs with `static_assert` | config objects (`VllmConfig`) + kernel registries |

An engineering rule from vLLM's own `csrc/AGENTS.md` is worth quoting as a design lesson: **a `.cu` is one unit of build
parallelism compiled once per architecture, so split on the *instantiation axis* (head size, output width, dtype,
block size) — kernels in include-only headers, one thin `.cu` per variant, one dispatch unit** — and *never* vary a
shared function body with a per-unit `#define` (identical symbols with different bodies are an ODR violation; the
linker keeps one copy and the other variants silently run the wrong code). That is a build-system lesson most kernel
projects learn the hard way.

## 10A.2 llama.cpp: the dispatch tree (verified, `ggml-cuda.cu:2535-2597`)

`ggml_cuda_mul_mat()` is the single entrance, and the order is the algorithm:

1. FWHT hint (`op_mul_mat_use_fwht`) → Walsh-Hadamard transform path.
2. `bad_padding_clear` (a compute-buffer view with padding that can't be cleared safely) or non-F32 inputs → **cuBLAS**.
3. `should_use_mmvf` → custom FP16 vector kernel (wins on GPUs without tensor cores or thin matrices).
4. `should_use_mmf` → custom FP16 GEMM.
5. Few-row MMQ check; **if not few-row and `should_use_mmvq(type, cc, ne11)` → `mul_mat_vec_q`**.
6. Few-row MMQ → `mul_mat_q_few`; else `should_use_mmq` → `mul_mat_q`.
7. FP8 E4M3 special path; final fallback cuBLAS.

`ne11` is the token/batch count. The MMVQ→MMQ cutoffs are *per-GPU, per-type constants in one function*
(`mmvq.cu:327-421`), tuned empirically: Ada (4090) Q2_K≤4, Q3_K≤6, others ≤8; **Blackwell (5090) Q2_K/Q3_K/Q4_K≤5,
Q5_K≤6, Q6_K≤7**; Volta Q2_K≤4/Q3_K≤6/Q4_K≤5/Q5_K≤6/Q6_K≤7; Jetson Orin K-quants ≤1 (so Orin uses MMQ almost
always); CDNA1 ranges from ≤7 (Q4_0/Q4_1) down to ≤2 (Q4_K). The comment explains the physics:
*"k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner."* `MMVQ_MAX_BATCH_SIZE = 8`,
`MMQ_DP4A_MAX_BATCH_SIZE = 64`, few-row MMQ fills columns up to 24.

## 10A.3 llama.cpp: the decode kernel, instruction by instruction (verified)

**`mul_mat_vec_q`** (`mmvq.cu:695-784`): template constants `qk` (block size), `qi` (ints per block), `vdr`
(values per dot per thread), `nwarps` and `rows_per_cuda_block` from compile-time parameter tables, physical warp size,
and `vec_dot_q_cuda = get_vec_dot_q_cuda(type)`. One block-group owns `rows_per_cuda_block` output rows; the K dimension
is walked `blocks_per_iter = vdr * nwarps * warp_size / qi` at a time. At kernel entry: **`ggml_cuda_pdl_sync()`** —
llama.cpp has adopted programmatic dependent launch — then channel/sample index math uses fast division/modulo. The
`has_fusion` template path fuses gate, biases, GLU op and NVFP4 scales into the same kernel; biases/gates are
prefetched early "on threads that won't die after partial sum calculation".

**The dot** (`vecdotq.cuh:118-137`, Q4_0 example): nibble pairs are masked out of packed int words (`v >> 0/4 &
0x0F0F0F0F`), then two `ggml_cuda_dp4a` calls accumulate 32 int8×uint8 products; the final float is
`d4 * (sumi * ds8.x − (8*vdr/QI4_0) * ds8.y)`. The second term **subtracts the code offset** using the activation
block's precomputed *sum* (`ds8.y = d·Σq`) — the whole dequantization is one fused integer expression, no float
per-element work. VDR constants (vecdotq.cuh:109-1418) are the tuning surface: Q4_0 2/4 (MMVQ/MMQ), Q4_K 2/8,
Q8_0 2/8, NVFP4 4/8, most IQ 2/2.

**Activation quantization** (`quantize.cu:54-101`): one thread per element; `warp_reduce_max<32>(|x|)`,
`d = amax/127`, `q = round(x/d)`, `sum = warp_reduce_sum(q)`; only lane 0 writes `y[ib].ds = make_half2(d, d*sum)`.
That single half2 is what makes the offset-subtraction dot above possible. MMQ uses richer D4/DS4/D2S6 scale/sum
layouts from `quantize_mmq_q8_1` (quantize.cu:462-595).

**Tensor-core paths** (`mma.cuh`): `tile<I,J,T,LAYOUT>` fragments, `ldmatrix.m8n8.x2/x4`, and inline PTX for
`mma.sync.m16n8k32.s8.s8.s32` int8 MMA (`:1096`), `m16n8k16` fp16 with fp32 accumulate (`:1313`), TF32 (`:1239`),
and block-scaled MXFP4/NVFP4 `m16n8k64` (`:1288/1295`). Per-arch `mmq-config-*.cuh` headers set `I=256`,
`J=8..128`, iteration K and layout flags; `use_mma_data_layout(cc)` selects AMD MFMA/WMMA or Turing MMA.

**Flash attention** (`fattn-tile.cuh:60`): config `CASE(128,128,8,256,2,64,64)` = head_dim 128 / V_dim 128 /
8 query rows / 256 threads / 2 blocks per SM / 64 Q per FA step / 64 K per step; max half `__float2half(65504/2)`
instead of −inf for the KQ max avoids NaN; quantized-K/V paths (`fattn-common.cuh:201-354`) read q4/q5/q8 caches
directly. Graph-level fusions combine RMS_NORM+MUL+ROPE+[VIEW+SET_ROWS] (`ggml-cuda.cu:3501, 5243-5273`) and
MUL_MAT+MUL_MAT+GLU for MoE (`:2375-2532`).

**CPU side** (`ggml-cpu/quants.c`): the same contract with SIMD macros — Q4_0 accumulates two 16-lane sums per
32-block and scales once (`:230-264`); K-quants dequantize to `int8 aux8[256]` and use 8 independent int32 partials
with per-16/32 scales, folding the min term through precomputed `bsums` (`:744-817`); IQ quants index codebook grids.
`type_traits_cpu[]` (`ggml-cpu.c:218-425`) binds each type to one `vec_dot`, its activation type, and `.nrows=2` on
ARM MATMUL targets. Identical block structs in `ggml-common.h` shared by C/CUDA/Metal/SYCL are what make this portable.

## 10A.4 vLLM: the paged-attention kernels (verified)

**The KV write** (`csrc/cache_kernels.cu:266-333`): `reshape_and_cache_kernel` — one block per token, one thread per
(head, head_size/x) pair. From `slot_mapping[token]`: `block_idx = slot/block_size`, `block_offset = slot%block_size`;
K is written into the layout `[block, head, head_size/x, block_size, x]`, V into `[block, head, head_size, block_size]`
(or an interleaved variant). `VEC_SIZE = 8` for 2-byte scalars, 4 otherwise; `CopyWithScaleOp` applies FP8 KV scales;
the index arithmetic itself *is* the layout documentation. This is the only paged-KV write kernel — all attention is
now library/Triton.

**Triton prefill** (`v1/attention/ops/prefix_prefill.py`, adapted from LightLLM): `_paged_kv_cache_offsets`
(`:39-120`) computes physical offsets per tile: `bn_logical = token_indices // PHYSICAL_BLOCK_SIZE`, a masked block
table load (padded lanes resolve to block 0, later load masks drop them), `internal = token % block_size`, and the
K offset formula `bn*stride_bs + head*stride_h + (d//x)*stride_d + internal*stride_bl + (d%x)*stride_x` — the exact
mirror of the CUDA writer. `_fwd_kernel` (`:124+`) is the tiled paged attention with `BLOCK_M/BLOCK_N`, GQA grouping,
sliding-window support, FP8 dequant, attention sinks and an optional `KV_FROM_CACHE` mode. Constants:
`BASE_BLOCK=128` on sm80+, `NUM_WARPS=8` (4 on ROCm).

**Triton decode** (`triton_decode_attention.py`, adapted from SGLang/LightLLM): two-stage flash-decoding —
`_fwd_kernel_stage1` (`:76+`) one program per (request, head, KV-split), maintaining online `e_max`, `e_sum`, `acc`
with a K loop and sliding-window start; partials go to `Att_Out`; `_fwd_kernel_stage2` reduces with LSE. GQA variant
`_fwd_grouped_kernel_stage1`, plus dedicated `_fwd_verify_kernel_stage1/2` for multi-query speculative verification.
Production prefill/decode on NVIDIA usually goes through `FlashAttentionImpl.forward` (`flash_attn.py:1284`) with FA3/FA4
varlen and TMA-canonicalized strides, or FlashInfer with NHD/HND layout — Triton is the portable path, not the only one.

## 10A.5 vLLM: fused MoE, sampling, verification (verified)

**`fused_moe_kernel`** (`model_executor/layers/fused_moe/fused_moe.py:333+`): a grouped GEMM over
`sorted_token_ids`/`expert_ids` produced by `moe_align_block_size`. Program IDs are mapped in **grouped order**
(`pid_m` within `GROUP_SIZE_M`, then `pid_n`) "to promote L2 reuse"; early-out past `num_tokens_post_padded`; tile
strides support fp8 W8A8, int8 W8A8/W8A16, blockwise scales (`group_n/group_k`), routed-weight scaling, `SWAP_AB`,
and **TMA tensor descriptors for the A gather and B load** (`USE_TD/USE_TMA_A/USE_TMA_B`); `SPLIT_K` and autotuned
configs live in JSON keyed by shape. Expert-parallel transports (DeepEP etc.) wrap the same kernel.

**`gumbel_sample`** (`v1/worker/gpu/sample/gumbel.py:290-399`): deterministic sampling as two kernels —
`_gumbel_sample_kernel` gives one CTA per (token, vocab block), applies bias/temperature in place, computes a
per-block Gumbel-max via murmur3 RNG keyed on `(seed, pos)`, and stores local (argmax, value); `_gumbel_combine_kernel`
reduces blocks, with an explicit rule: *"Match torch.argmax: the first NaN wins, otherwise the first maximum."*
Per-request seeds and absolute positions make the draw invariant to batch composition — this kernel is the reason
vLLM can claim reproducible sampling without a global RNG state.

**`_rejection_kernel`** (`v1/worker/gpu/spec_decode/rejection_sampler_utils.py:519+`): one program per request walks
the draft window; greedy accepts iff `draft == global target argmax` (argmax from per-8,192-vocab-block partials);
stochastic paths use `u = tl_rand32(spec_step_seed(seed,i), pos)` with **block verification** (Sun et al. 2024)
accumulating `cumulative_log_p = min(log_p + target_lp − draft_lp, 0)`, a synthetic-rate mode, and a fly/entropy
window; rejected positions are resampled from residual mass in a separate kernel. Per-block stats
(`VOCAB_BLOCK_SIZE=8192`) avoid materializing a full softmax; logits are chunked to 1 GiB.

**Quantization kernels** (`csrc/quantization/`): a deliberate library stack — CUTLASS `scaled_mm_c3x` with separate
SM90/SM100/SM120 units (blockwise FP8), `machete_*` (Hopper W4A16, CUTLASS-based, prepacked layout), `marlin.cu`
(W4A16/W8A16), W4A8 CUTLASS grouped MM, NVFP4 scaled-M SM120 kernels, hadamard transforms, and fused
layernorm+quant / silu+quant. `eager_bypass_custom_op` (utils/torch_utils.py:1049) makes eager calls go straight to
the C++ op ("dispatch costs several A-ops per call"), while Dynamo tracing keeps the dispatcher.

## 10A.6 Side-by-side: the same operation, two philosophies

| Operation | llama.cpp | vLLM V1 |
|---|---|---|
| Weight×activation | `vec_dot_qX_q8_1` fused dequant-dot, VDR per type (dp4a) | vendor GEMM (CUTLASS/Machete/Marlin/DeepGEMM) or Triton MoE, scales separate |
| Activation quant | `quantize_q8_1`, warp amax, `ds=(d,d·Σq)` | per-token/per-block FP8 quant kernels (`per_token_group_quant.cu`) or activation fusion |
| Attention | hand-written `fattn_*` tile configs per head_dim/arch | FlashAttention/FlashInfer varlen + paged Triton fallback |
| KV write | fused into attention (`fattn` K/V dequant paths, SET_ROWS) | dedicated `reshape_and_cache` kernel + block tables |
| KV memory | linear per-context cache, graph reuse | paged blocks with hash-prefix cache, CoW + step fences |
| Sampling | sampler chain of small kernels, rejection sampling in `common/sampling.cpp` | Triton Gumbel argmax + rejection sampler with per-block stats |
| Launch overhead | graph reuse, fusion passes, PDL | 3 CUDA graph modes, padding to uniform shape, bypass dispatch |
| Kernel portability | one `ggml-common.h` for all backends | Triton + per-arch C++ variants; `csrc/AGENTS.md` split rules |

## 10A.7 What each should steal from the other

- **llama.cpp → vLLM**: a *single source of truth for quant layout* (`ggml-common.h` with `static_assert` structs).
  vLLM's strength (pluggable quant methods) is also its weakness: scale layouts live in each method. A shared
  layout header plus per-backend dot kernels would cut a class of bugs.
- **vLLM → llama.cpp**: the **KVConnector / step-fence / prefix-hash** machinery. llama.cpp's server has slots but no
  cross-request prefix sharing; SGLang and vLLM prove this is the biggest single TTFT win for agent traffic.
- **Both → your engine**: PDL (both now use it), in-kernel activation quantization done once, fixed reduction orders,
  per-arch thresholds in one place, and a parity test per kernel. The best general engine is a careful *collection*
  of specialization decisions, not one magic kernel.

---

# PART 10B — IQ4_NL DECODE VEC_DOT: ROOT-CAUSE PLAYBOOK FOR A CUSTOM ENGINE

*Trigger: a custom/forked engine gets **~0.5x llama.cpp decode** with IQ4_NL weights under continuous batching, while
prefill is ~25% faster. This signature is diagnostic: the compute-bound path (tensor-core GEMM) is already good; the
memory-bound per-token vec_dot path is losing ~2x. The evidence below is from source, including a measured 2x trap in
basalt's own notes that matches the symptom exactly.*

## 10B.0 Read the symptom first

| Observation | What it rules out | What it points at |
|---|---|---|
| Prefill +25% vs llama.cpp | your GEMM/attention/quantization-layout path, scheduler, and memory placement are sound | not a global format bug, not a loader bug |
| Decode ~0.5x | not launch overhead alone (that would hit prefill too, though less), not KV bandwidth alone | **per-token weight-streaming kernel** — the IQ4_NL vec_dot |
| Continuous batching | the batch size changes which kernel *should* run | possibly the wrong decode kernel family for your batch regime |

Do the roofline check before touching code: `expected_ms_per_token ≈ active_weight_bytes / effective_BW`. For IQ4_NL
(4.5 bits/weight), an 8B model is ~4.5 GB; at an effective 1.2–1.5 TB/s on a 5090 that is ~3–3.8 ms/token → ~260–330
tok/s ceiling. If you measure ~130–165, you are paying a near-exact 2x tax; that is the signature of a single
pathological operation, not a set of small inefficiencies.

## 10B.1 Hypothesis 1 (highest probability): divergent codebook lookup

**IQ4_NL is the only common GGUF format with a *nonlinear* 16-entry codebook.** Block layout (`ggml-common.h:447-452`):
`d` (fp16) + `qs[16]` bytes, 32 values per 18-byte block; each nibble indexes
`kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}` (exact table at `ggml-common.h:1120`;
same values in basalt `s_gemv.cu:30-31`).

**What llama.cpp does** (`vecdotq.cuh:34-79`, `1396-1415`): `get_int_from_table_16(q4, table)` never reads memory. On
CUDA it uses `__byte_perm` — a single hardware byte-select instruction keyed by 3-bit indices — twice for the low/high
table halves, then two more permutes to put even/odd nibbles in order (6 register instructions total). The dot then
does two `ggml_cuda_dp4a` calls and one scale:
`d = __half2float(bq4->d) * __low2float(bq8_1->ds); return d * sumi;`
VDR is 2 for MMVQ, 4 for MMQ (`vecdotq.cuh:1393-1394`). **Zero divergent memory traffic.**

**What basalt measured** (`s_gemv.cu:19-45`): putting the codebook in `__constant__` seems right ("every thread reads
the same 16 values"), but it is exactly backwards — constant memory is fast only when every lane reads the *same*
address, and a nonlinear codebook means every lane reads a *different* index. Forcing the affine codebook to remove
only the table read (identical traffic and instruction count otherwise) showed **the constant-memory read cost about
twice the time of the whole kernel**. Basalt's fix: copy the 16 bytes into **shared memory once per block** and index
there (`decode_tbl`, ≤4-way bank conflicts).

**Your checklist item #1:** find the IQ4_NL dequant in your kernel. If it is `__constant__ kIq4Nl[code]`, a global
array lookup, or a switch/if-chain per nibble, you have found your 2x. Fix with either:
- the `__byte_perm` shuffle trick from `vecdotq.cuh:34-79` (fastest; no memory at all), or
- a 16-byte shared-memory table staged once per block (basalt's `decode_tbl`, simpler, still fast).

This single change plausibly closes your entire gap.

## 10B.2 Hypothesis 2: wrong activation format for IQ4_NL

The activation contract is a property of the *tensor*, not of "4-bit": llama.cpp's CPU traits bind IQ4_NL to
`ggml_vec_dot_iq4_nl_q8_0` with **`vec_dot_type = Q8_0`** (`ggml-cpu.c:389-393`), and the CUDA path uses **Q8_1**
(32-value blocks: 128 int8 codes + half2 `ds = (d, d·Σq)`). It does **not** use Q8_K (256-value blocks with `bsums[16]`
for a min term) — IQ4_NL has no min term. Basalt's rule (`layer.cpp:126-130`) is even sharper: *code_bits cannot tell
you which activation format a legacy 4/8-bit tensor wants* — IQ4_NL and IQ4_XS are indistinguishable from S-form
attributes, so the choice comes from the manifest's `source_type`. `wants_q8k()` false → `s_gemv_q8_0_split`, not
`_q8k_split`.

**Checklist #2:** confirm your IQ4_NL GEMV reads 32-element Q8_0/Q8_1 activation blocks, quantizes activations **once
per tensor** (not once per output row — basalt stages both `x80` and `xq8k` images once and picks), applies the block
scale `d_w · d_x` **after** the integer dot, and does not compute/consume `bsums`. A Q8_K mismatch costs work and
alignment and can silently change results.

## 10B.3 Hypothesis 3: wrong kernel family for continuous batching

Decode kernel selection is a *batch-size* problem. llama.cpp's exact thresholds (`mmvq.cu:327-421`): `MMVQ_MAX_BATCH_SIZE=8`,
`MMQ_DP4A_MAX_BATCH_SIZE=64`, few-row MMQ up to ~24 columns; Blackwell cutoffs Q2_K/Q3_K/Q4_K≤5, Q5_K≤6, Q6_K≤7,
default≤8; Orin K-quants≤1. Dispatch order (`ggml-cuda.cu:2535-2597`): FWHT → cuBLAS precheck → MMVF → MMF →
few-row check → **MMVQ** → few-row MMQ → MMQ → FP8 → cuBLAS. A GEMV kernel that re-reads the weight matrix once per row
is fine at batch 1 but becomes N× traffic at batch 8–32 — exactly the regime "continuous batching" implies.

**Checklist #3:** log the kernel actually launched per layer at your typical running-batch size. If your engine runs
the GEMV vec_dot for all batches, add a tensor-core MMQ path (or at least a shared-weight "few-row" path) around 8
rows, and measure the crossover on *your* GPU rather than copying llama.cpp's constants.

## 10B.4 Hypotheses 4–7 (smaller but common)

4. **No PDL / no graph replay**: llama.cpp now calls `ggml_cuda_pdl_sync()` in `mul_mat_vec_q` and
   `ggml_cuda_pdl_lc()` in `quantize_q8_1`; basalt's whole decode chain is a PdlScope (`pdl.hpp`), and both engines
   capture decode graphs. Without them, 5–10 µs of launch gap × ~100 kernels/layer can dwarf the dot itself.
5. **Fusion**: `mul_mat_vec_q`'s `has_fusion` path folds gate, bias, GLU and NVFP4 scales into the GEMV
   (`mmvq.cu:755-784`). Separate post-kernels cost a full activation round trip each.
6. **Coalescing/VDR**: 18-byte IQ4_NL blocks are unaligned; the dot's `get_int_b2` reads 4 bytes at a time, VDR=2. A
   thread mapping that reads one nibble per thread or one block per thread (instead of the int-word pattern) doubles
   or quadruples memory transactions.
7. **Parity drift**: the codebook table must be byte-exact (16 int8 values above). If your engine's converter
   requantized IQ4_NL (or reused IQ4_XS indexing), results will differ from llama.cpp before performance matters.
   Establish a per-block parity test against `ggml_vec_dot_iq4_nl_q8_0` / `vec_dot_iq4_nl_q8_1` first.

## 10B.5 Profiler checklist (what to collect, and the decision tree)

**Nsight Systems (timeline)** — answers "where is the time?":
- Are decode steps one replayed CUDA graph or a long chain of tiny kernels? Gaps between kernels → fix #4 first.
- What fraction of a step is the GEMV kernels vs attention/head/sampling? If GEMV dominates, continue below.
- Are H2D/D2H copies on the critical path? (Activation staging, sampling readback.)

**NCU (kernel)** — answers "why is this kernel slow?":
- `dram__bytes_read.sum` vs the theoretical weight bytes for the layer. If read bytes ≈ 2× expected → your kernel
  is reading weights twice (batch dispatch or redundant staging).
- `dram__throughput.avg.pct_of_peak_sustained_elapsed` — below ~60% on a memory-bound GEMV → coalescing/occupancy
  problem, not a math problem.
- Constant-cache sector/request counters (`l1tex__t_sectors_pipe_lsu_mem_const_op_ld.sum` or equivalent) — **any
  significant constant-memory traffic in the IQ4_NL dot is the bug from §10B.1**.
- Shared-memory wavefronts / bank conflicts (`l1tex__data_pipe_lsu_wavefronts_mem_shared.sum`) — if you used the
  shared-table fix, confirm it is ≤4-way.
- `smsp__inst_executed.sum` and `smsp__warp_issue_stalled_long_scoreboard...` — a high instruction count with
  long-scoreboard stalls again means a memory lookup in the inner loop; `__byte_perm` should show near-zero.
- Occupancy and `smsp__average_warps_active...` — VDR=2 with too few warps per block leaves HBM latency exposed.

**The bisect protocol** — run these A/Bs in order; each isolates one hypothesis:
1. Replace the codebook lookup with `__byte_perm` (or shared table). If decode jumps ~2x → done, hypothesis 1.
2. Force batch=1 vs batch=8 decode. If batch=1 is near llama.cpp and batch=8 collapses → hypothesis 3.
3. Toggle graph capture. If the gap is mostly inter-kernel → hypothesis 4.
4. Swap Q8_K activations for Q8_0/Q8_1. If correctness or speed changes → hypothesis 2.
5. Compare your per-layer GEMV bytes (NCU) against `weights_bytes = n_row * n_col * 4.5/8`. Any multiplier → #3/#6.

## 10B.6 The ranked fix list

1. **Kill the divergent codebook read** — `__byte_perm` trick (source: `vecdotq.cuh:34-79`) or shared table
   (`s_gemv.cu:41-45`). Expected: up to 2x, your whole gap.
2. **Use Q8_0/Q8_1 activations with one quantization per tensor**; scale after dot; no bsums.
3. **Dispatch by batch**: GEMV ≤8 rows, few-row/shared-weight path ~8–24, tensor-core MMQ above; measure cutoffs.
4. **PDL + CUDA graphs**: stage weights before `pdl_wait`, keep per-step scalars in device buffers (the QSA step-buffer
   rule from Part 10 §10.6), capture per composition.
5. **Fuse gate/bias/GLU into the GEMV** epilogue; avoid extra activation round trips.
6. **Fix thread mapping/coalescing** to the VDR int-word pattern; verify read bytes with NCU.
7. **Re-establish parity** against the ggml reference on random blocks before and after each change.

## 10B.7 What would let me pinpoint it further

Send me: (a) GPU model and measured tok/s vs llama.cpp at batch 1 and at your typical batch; (b) the inner 20 lines of
your IQ4_NL dequant/dot; (c) activation block type used; (d) Nsight Systems step timeline or the NCU metrics above.
With those I can map the exact cause and hand you a specification of what the kernel must contain. **No kernel source is
written in this document — only requirements and checks.**

## 10B.8 Case study: sm_50 GTX 960M, Qwen3-0.6B-IQ4_NL (measured data supplied)

| Test | llama.cpp CUDA (e412c6f) | NVE GPU | NVE vs llama.cpp |
|---|---|---|---|
| Prefill pp105 | 406.5 ± 0.7 t/s | ~521 (490–723, median) | **1.28x faster** |
| Prefill pp512 | 742.2 ± 0.8 t/s | — | — |
| Decode tg32 | 63.3 ± 2.4 t/s | ~33.3 t/s (ctx 105) | **0.53x** |
| Decode tg128 | 64.2 ± 0.1 t/s | ~30 t/s | **0.47x** |
| pp105 + tg32 | 180.8 ± 1.0 t/s | — | — |
| Decode ctx 1/32/64/128 | — | 34.3 / 35.1 / 30.2 / 29.5 t/s | — |

**Interpretation (static analysis, no GPU here):**
- NVE wins prefill → the compute path is sound; do not touch it. The task is a separate decode kernel, not a rewrite.
- NVE decode is ~0.5x and nearly **flat across context 1→128** → weights dominate, KV is not the problem. Do not spend
  effort on KV quantization for this model.
- Roofline on this card: 358 MiB × 63 t/s ≈ **22.5 GB/s** (llama.cpp) and ×30 t/s ≈ **10.7 GB/s** (NVE), against a
  GTX 960M peak around 80 GB/s (~28% and ~13%). With 5 SMs and **no hardware dp4a**, this is as much an *integer
  instruction-throughput* problem as a bandwidth problem — the lever is fewer instructions per weight, not just more
  bytes/s.
- What llama.cpp actually runs on sm_50 (verified source): decode → `mul_mat_vec_q` (generic threshold `ne11 <= 8`,
  `mmvq.cu:444`), **software dp4a** byte-extract fallback (`common.cuh:801-807`: four byte multiplies and adds),
  `__byte_perm` codebook lookup (`vecdotq.cuh:34-79`), Q8_1 activations. Dense **MMQ is disabled** on pre-DP4A GPUs
  (`mmq.cu:452-456`), so its strong prefill comes from a different path entirely.

**What the decode kernel should contain (specification only):**
1. Codebook: the 16 nonlinear values accessed via the PRMT/`__byte_perm` register shuffle or a 16-byte shared copy
   staged once per block — never a divergent `__constant__`/global lookup per nibble. *(Maxwell supports PRMT.)*
2. Software dp4a: the byte-extract multiply-add form, since `__dp4a` requires sm_61+; budget the instruction count per
   four weights and keep it near llama.cpp's four-multiplier form.
3. Activation contract: Q8_0/Q8_1 with 32-element blocks, `d` and precomputed sum `ds=(d,d·Σq)`; quantize once per
   tensor per layer, not per output row; apply the weight scale after the integer dot; no Q8_K/bsums for IQ4_NL.
4. Mapping: one block per output row, VDR=2, warps from the generic table (4 warps for 1–4 columns, 2 for 5–8),
   int-word loads rather than per-nibble loads (`mmvq.cu:469-484`).
5. Fusion: gate, bias, GLU and scales in the GEMV epilogue so no extra activation round trip is needed.
6. **No PDL on sm_50** — `griddepcontrol` requires sm_90. Use a captured CUDA graph for the whole decode step and a
   low kernel count instead; this reverses the PDL advice given for Blackwell in Parts 2 and 10.
7. Dispatch: keep the GEMV for ≤8 rows; a separate tiled int8 SIMT path is needed above that (no tensor cores here).
   Keep NVE's existing prefill GEMM untouched.
8. Parity first: exact codebook table and a per-block dot comparison against the ggml reference before any timing.

**Measure on the GPU machine (not here):** Nsight Systems — is one decode step one graph, and what fraction is GEMV?
NCU on the GEMV — instructions per weight, constant-cache sectors (any nonzero traffic = hypothesis 1), achieved
occupancy, DRAM throughput %, shared-memory wavefronts. Then A/B in this order: codebook lookup, activation format,
batch dispatch, graph capture.

---

# PART 11 — COMPARATIVE ENGINE DESIGN: SCHEDULERS, KV, BATCHING

Part 10 compared the kernels; this part compares the *loops that call them*. The eight repos turn out to disagree
sharply on five questions.

## 11.1 What is a "batch"?

| Engine | Unit of work | How it is formed | Identity guarantee |
|---|---|---|---|
| **basalt** | a **verify window** of 1–8 rows (anchor + drafts) | per request, the draft policy picks T from calibrated chances; multi-slot batching unions *segments* of sessions into one window | bitwise row-invariance; solo == batched, drafts don't change greedy tokens |
| **DeepInfer** | per-request decode rows `1 + #drafts`, **varlen** split by confidence scheduler | `MTPVarlen::schedule` allocates a global `total_q` budget from measured throughput curves, then splits per request | batch-invariant mode; deterministic sampling with `seq_seed` |
| **vLLM V1** | a token budget across requests | one equation: `num_new_tokens = tokens_with_spec + placeholders − num_computed_tokens`; no "prefill phase/decode phase" | prefix cache + fences + CoW safety; audit via tests |
| **SGLang** | continuous mixed batches (prefill-first, decode fallback, mixed when memory allows) | `PrefillAdder` token+KV budgets, radix prefix matches, `FutureMap` relay | page-aligned radix node splits, lock refs, TLRU/LFU strategies; no bitwise gate (statistical library tests) |
| **Strata** | a verify window (T rows) with one CUDA graph per width | `DraftPolicy::choose` learns per-width costs; 1–8 rows, mix of MTP/dflash2/lookup drafts | exact-match acceptance; per-row penalties |
| **llama.cpp** | `llama_batch` of tokens (unified prefill/decode) | server slots + a batching queue | n/a (single-tenant semantics) |
| **airllm** | one token (one full model pass) | HF `generate()` | matches full-load reference |
| **BitNet** | llama.cpp server slots | continuous batching (`-cb`) | inherited |

**The deep split**: vLLM/SGLang/DeepInfer *batch across requests* to keep B high (decode is memory-bound); basalt
solves the same problem *within* a request using speculation, then extends it across slots via segments. basalt's
docs explain why it stayed with windows: "a batch is the same window with rows from several conversations" — one
code path, proven bitwise, no separate batching mode.

## 11.2 Prefill/decode mixing

- **vLLM V1**: the scheduler's uniform equation literally abolishes the distinction; chunked prefill caps a step's
  prefill tokens, a hybrid Triton op handles mixed steps, and decode batches are padded to uniform shape so FULL CUDA
  graphs stay valid. Prefix caching interacts via `get_computed_blocks` and CoW fences.
- **DeepInfer**: C++ scheduler DP-votes prefill-vs-decode across ranks (ALL/ANY intervals), prefill is eager chunked
  with CP alignment, decode uses graphs; ZOS makes the CPU scheduler one step behind the GPU and corrects stale
  metadata on-device. This is "disaggregation-shaped" scheduling *within* a process.
- **basalt**: a fresh prompt part ≤16K is read at once and slots wait; a longer one runs on its own thread beside
  decoding slots (with CPU share 0.6); ≤64-token fresh parts go through decode windows. Prompt workspaces and KV are
  *borrowed from the expert cache's tail*, so prefill and decode negotiate VRAM rather than just tokens.
- **Strata**: similar chunk+ring strategy; the CPU share is derived from measured PCIe time; a layer-major walk exists
  for when most experts are resident.
- **airllm**: no mixing — every token pays a full disk streaming pass.

## 11.3 KV cache ownership — four philosophies

1. **Paged, per-request tables with a free-list and prefix hashes** — vLLM: block size 64, one backing `int8` buffer
   with strided views, chained block hashes, CoW pairs fenced by step sequence, per-model manager types (full/SWA/
   circular/Mamba/cross-attention), memory profiled before capacity is fixed.
2. **Radix tree over tokens with paged pools** — SGLang (Part 8): prefix sharing is a data structure, not a cache-hit
   optimization; page-aligned matching with gallop+binary search, node splits on partial matches, lock refs for
   concurrent requests, and 8 pluggable eviction strategies (LRU/LFU/FIFO/**TLRU**/StateCost…). Best fit for agent
   workloads that replay the same long system prompt. Paged allocation itself runs in Triton kernels.
3. **Elastic arena with VMM** — basalt: one reserved VA range per KV array, page-major, `map(cells)`/`unmap` as
   contexts grow/shrink, borrowed from the expert cache's tail up to a published `kv_ceiling()`; int8/q4/k8v4 formats;
   conversations checkpointed at link speed with two stored turns per slot.
4. **RAM as the tier of record, VRAM as a read-through cache** — Strata: authoritative K/V in device-mapped pinned
   host memory, VRAM holds a CLOCK-swept page pool (1 page = 4 cells = one indexer block), writes always update host
   first so no invalidation is ever needed — not after a rejected draft, not after a conversation resume.
5. **Latent/compressed state** — DeepInfer & basalt's MLA models: MLA latents + compressed KV rings + per-token SWA
   state; the KV store is a *model feature*, not just a cache. airllm has no persistent KV of its own (HF's
   `DynamicCache` lives during generation).

## 11.4 Scheduling adversaries: preemption, admission, and memory floors

- **vLLM**: three waiting queues (`waiting`, `kv_holding_waiting`, `async_kv_waiting`), watermark checks, LCFS-ish
  victim = `running[-1]` (or priority-ranked), preemption rolls back KV and in-flight tokens, deferred frees guard CoW.
- **DeepInfer**: LCFS sort by output length, recompute-preempt back to the waiting-queue head, *optimistic* KV commit
  with accepted-only backfill, plus a CPU (gloo) DP-vote group to keep scheduling off NCCL.
- **basalt**: admission by slot context (`max_context/N`, or `--slot-full-context`), session affinity by header ids,
  longest-prefix slot matching; memory floors enforced before placement (VRAM reserve, RAM reserve, page-cache floor);
  a request waits up to 30 s for RAM to return.
- **Strata**: RAM guard steps chunk size 32K→16K→8K; BYIELD parks a partial prompt into a slot at a chunk boundary.
- **airllm**: no admission — it simply always fits by construction.

## 11.5 The role of measurement in the loop

This is where the engines differ most in maturity:

| Engine | What it measures at runtime | What it feeds |
|---|---|---|
| basalt | `PROBE rates` (PCIe/HBM/RAM/CPU experts), `dm_stat` per-tier wait times, adaptive routing counts with decay 0.85, `dl`/`acc` per request | tier placement, window-length policy, prompt CPU share, peer shares |
| DeepInfer | startup decode-perf curve (5 timed graph replays/batch), forward/sampler runtime estimators (5000-sample median), `batch_confidence_error` | **the per-step draft-budget optimization** — a closed control loop |
| vLLM | `determine_available_memory` profile run + graph memory estimate | number of KV blocks |
| Strata | per-arch default tables, CPU-share auto rule `3.4×F` from PCIe time, DraftBandit per-request drafter choice | chunk size, drafter selection, CPU/GPU split |
| SGLang | (Part 8) | (Part 8) |
| airllm/BitNet | benchmark scripts, tuner for tile sizes | offline tuning only |

DeepInfer's confidence scheduler is the most explicit feedback loop: it literally solves `max Σrate / time_ms` using a
measured decode curve every step. basalt's draft policy is similar in spirit but uses learned cost models rather than
a profiled curve. vLLM's scheduler is deliberately *not* feedback-driven — its budgets are static config plus prefix
hits.

## 11.6 Process models

- **basalt & Strata**: one C++ engine process + Python server over **stdin/stdout line protocols**, with raw `read(2)`
  on the engine side and a watchdog. The protocol is the integration API (language-agnostic).
- **vLLM**: EngineCore in a ZMQ-multiprocess process with AsyncLLM in the frontend, multiple GPU workers via
  MultiprocExecutor, async output handler and detokenizer; heavy but isolates engine crashes.
- **DeepInfer**: DP ranks as separate processes (`launch_dp`), a C++ scheduler embedded via pybind in the driver
  process, follower workers via broadcast RPC, CPU-gloo mirror groups for ZOS voting.
- **llama.cpp**: single-process server with slot threads; BitNet wraps it as a subprocess.
- **airllm**: in-process Python, nothing else.

## 11.7 Synthesis — the design space mapped

```
                           general ←—————————————————→ specialized
   datacenter   DeepInfer ─── vLLM ─── SGLang ─────────── (per-model paths)
        │       (one model,      (max pluggability)  (prefix-heavy traffic)
        │        max scale)
        │
   desktop     airllm ── Strata ───────── basalt ── BitNet
               (disk       (broad backends,   (one GPU,     (ternary,
                streaming)  product polish)    deep model)   CPU focus)
                            ↑ shared idea: tiered experts + windows + hardware probes
```

If you are building an engine, pick the cell that matches your constraints; then the relevant chapters of this
document tell you exactly which mechanisms to copy and which to avoid. The blueprint (Part 12) sits at the
"specialized but principled" end because that is where the measured wins in this collection are largest.


# PART 12 — THE BLUEPRINT: DESIGNING AND BUILDING YOUR OWN ENGINE

Everything before this part was evidence. This part is the design that the evidence supports. It is written as the
spec for a *new* engine — call it yours — that takes the proven ideas from all eight repos and assembles them.

## 12.0 Choose your point in the design space first

Answer these five questions before writing a line of code; every repo here made different choices and lived with them:

| Question | Options (from the collection) | Who chose what |
|---|---|---|
| Target hardware | one GPU gen (basalt) / many (llama.cpp, Strata) / datacenter only (DeepInfer) / CPU (BitNet) | decides your kernel budget ×10 |
| Model families | one family, deep (basalt) / a hub of many (vLLM, SGLang) / generic graphs (llama.cpp) | decides whether you write adapters or a model DSL |
| Weights format | your own (basalt `.basalt`) / GGUF (llama.cpp, basalt also reads it) / safetensors (vLLM, SGLang, airllm) | decides your loader and your quant story |
| Compute path | hand kernels per format (basalt, llama.cpp) / vendor libs + a few customs (vLLM, SGLang, DeepInfer) | decides years of your life |
| Batching model | windows (basalt) / continuous batches (vLLM/SGLang) / single stream (airllm) | decides your scheduler |

**The recommendation this document's evidence supports:** if you want *fast* on hardware you own, be basalt: pick the
GPU generation, pick 1–3 model families, own the file format, write the two kernel families (GEMV + GEMM) for your
quant formats, and build the identity-test harness on day one. If you want *useful to many people*, be a thin vLLM:
adopt kernels, own the scheduler and cache. Do not try to be both at once (that is the trap Strata's breadth and
vLLM's generality each pay for in different ways).

## 12.1 The architecture skeleton (proven, in dependency order)

```
┌─ protocol/      HTTP + SSE (OpenAI/Anthropic shapes)          [borrow: vLLM entrypoints, basalt serve/protocol]
├─ scheduler/     queues, admission, continuous batching,       [borrow: vLLM V1 core, SGLang scheduler]
│                 chunked prefill, preemption, prefix reuse
├─ engine/        session/request state, decode loop,           [borrow: basalt decode_loop + batch_round]
│                 speculative policy, grammar guard
├─ kv/            allocator (paged), formats (fp16/int8/q4),    [borrow: vLLM kv_cache_manager + SGLang pools,
│                 prefix tree, offload                            basalt elastic arena]
├─ model/         adapter seam: geometry + session interface    [copy: basalt adapter.hpp verbatim in spirit]
├─ exec/          worker/model-runner: graph capture, PDL,      [borrow: vLLM gpu_model_runner, basalt batch_driver]
│                 stream order, one-sync-per-round
├─ kernels/       GEMV (memory-bound) + GEMM (compute-bound)    [borrow: llama.cpp ggml-cuda + basalt window_gemm]
│                 + attention (prefill varlen / decode)         [borrow: FA/FlashInfer; write your own only if needed]
│                 + norm/rope/sampling elementwise
├─ mem/           weights: plan-then-place loader, mmap,        [borrow: basalt loader/VMM + llama.cpp mmap]
│                 pinned staging, tier policy
└─ tools/         converter (checkpoint → your pack), probe,    [copy: basalt convert.py discipline]
                  parity tests, bench harness
```

Layering rules, taken from the repos that enforced them:
- Shared code never names a model (basalt's `check_model_layering.sh`) — enforce it in CI from day one.
- One seam between engine and models (basalt adapter) — everything else is shared code.
- Kernels get a parity test and a microbench line at birth (basalt `adding-a-model.md`).

## 12.2 The seven components, specified

### (1) The weight plan and loader — *plan, then place, once*

- Two-phase start (basalt): `plan(req) → LoadPlan{byte ranges → destinations}` → one unbuffered placement pass on a
  thread pool (card ranges first, streamed through small pinned staging; then RAM; pin late). One progress figure.
- Memory floors computed *before* placement: VRAM reserve (never let the driver page VRAM), RAM reserve, page-cache
  floor for file-tier weights (basalt: one prompt chunk's reads + two layers' experts, ≥4 GiB).
- Weights live at addresses that never move during serving; every kernel receives plain pointers. No allocations in
  the hot loop (llama.cpp's rule).
- If you support more VRAM than weights: pre-reserve VMM/CUDA VA for the expert arena so tiers can grow/shrink
  *within* one reservation without re-mapping the world (basalt `core/vmm.cpp` pattern).

### (2) Quantization — pick two formats and go deep

The collection's proven set, per role:

| Role | Format | Why | Proof |
|---|---|---|---|
| Decode-dominant weights (MoE experts) | NVFP4 (E2M1+UE4M3, 16-groups) or Q4_K/Q6_K | half/quarter the decode bytes; group scales bound error | basalt experts; llama.cpp K-quants |
| Dense projections (prefill-heavy) | Q6_K / Q8_0 / FP8 | quality at modest size; tensor-core friendly | basalt DQ6_K; vLLM fp8 |
| Activations for GEMV | Q8_0 (per-32) or Q8_1 | integer dot products, dp4a/VNNI, exact | llama.cpp mmvq; basalt s2_gemv |
| Activations for GEMM | Q8_1 with 32-wide groups (mma-compatible) | loads as int8 tiles into mma path | llama.cpp MMQ; basalt mmq |
| The floor | ternary 2-bit + int8 acts | BitNet's proof that ~1.58 bits *works* when the model is trained for it | BitNet |

**Do what basalt did:** define *one* on-disk layout per format with the scale plane positioned for your GEMM's TMA
swizzle (NVFP4_PLANES, §2.3), convert once, verify by SHA + re-rounding, and never requant at runtime.

### (3) Kernels — the minimum viable set is six families

1. **Decode GEMV** (memory-bound, rows ≤ 8): one thread/warp per output row; activations pre-quantized once
   (Q8_0/Q8_1); weights dequantized in registers; FP32 accumulate. Threshold: dispatch to GEMM when rows > ~8
   (llama.cpp's `mmvq vs mmq` split; basalt TPR=32 rows for shared path, verify windows ≤16).
2. **Prefill GEMM** (compute-bound): quantized-A × quantized-B tensor-core path (llama.cpp MMQ design: A as Q8_1
   32-groups, B dequant to mma fragments, K-tiles, split-K only when deterministic). Or vendor FP8/BF16 GEMM + your
   dequant epilogues if you accept dependency on CUTLASS/cuBLAS (vLLM/SGLang path).
3. **Attention**: prefill = varlen flash attention (borrow FlashAttention/FlashInfer — do not write your own first);
   decode = paged KV attention kernel (borrow vLLM paged attn v2 / FlashInfer). If you need MLA or hybrid
   recurrences, that's model-specific work (basalt's MLA + indexer kernels, GDN kernels).
4. **Norm/rope/activation/sampling**: small, fused where free (basalt `norm_pack` fusing RMS into activation staging;
   SwiGLU epilogue in window_gemm).
5. **KV quant/dequant** if you ship int8/q4 KV (basalt kv_q8/kv_q4; vLLM k-v quant).
6. **The MoE tail**: router top-k (small), then *the dispatch problem* — see (5) below.

Speed rules extracted from the codebase evidence:
- Activation quantization is done *once per tensor per layer*, into a reusable scratch (basalt layer.cpp's x80/xq8k
  two-image trick), never inside the GEMV.
- Codebooks live in shared memory, never `__constant__`, for divergent reads (basalt s_gemv.cu's measured 2× loss).
- Chain kernels with PDL on Hopper/Blackwell: next kernel stages weights during the previous kernel's tail
  (basalt pdl.hpp; the whole decode chain is PDL2).
- Every launch config is a named constant with a comment saying what it was measured against (basalt style).
- CPU code paths: runtime ISA probe, per-file ISA flags, VNNI for int8 dots (basalt kernels/cpu; llama.cpp quants).

### (4) The KV cache — page it, index it, share it

- Allocate blocks (basalt: 2 MiB-aligned; vLLM: 16-token blocks) with a free list; per-request block tables.
- Per-layer pools (K, V separate or fused; fp16/int8/q4 as formats).
- Prefix sharing: either a radix tree over token ids (SGLang RadixAttention — the cleaner structure) or hash-chained
  blocks (vLLM V1). For a chat server, this is *the* feature: system prompts become free.
- Checkpoints (basalt): save/restore slot state (system prompt + last turn) at full link speed into page-locked
  buffers; restore beats recompute for any prompt ≥ a few hundred tokens.
- Elastic sizing: let KV grow by borrowing from another pool's tail (basalt elastic KV), with a hard ceiling
  (`kv_ceiling()`) surfaced to clients.

### (5) MoE — solve the union problem or it solves you

Tiered experts (basalt's four tiers) with these mechanics, in order of importance:
1. **Group by distinct expert, then read once** (basalt `dm_group`): never compute the same expert's rows twice.
2. **Decide tiers on the GPU, in the kernel** (basalt dm_route): the router's ids land, the kernel classifies every
   (token, expert) into VRAM/peer/CPU/file and publishes a ring; host code never sees the hot path.
3. **CPU pool with doorbells**: page-locked RAM, pinned result rows, persistent GPU kernel polls a mapped ring;
   workers compute AVX2/VNNI dots; GPU waits only for what it actually needs (`dm_stat` records the wait distribution).
4. **Adaptive tier with decayed counts** (basalt: decay 0.85, swaps 96/round, rounds counted in windows not clocks —
   deterministic output).
5. **Batch honestly**: know the MoE caveat (§1.3) and measure it; if experts overflow to RAM, multi-conversation
   batching can lose to in-turn windows — publish the trade-off table like basalt did.

### (6) Speculation — the highest-leverage 10% of code

- Draft with the cheapest source: an MTP/draft layer if the checkpoint has one (basalt, DeepInfer), else n-gram/prompt
  lookup (basalt suffix_drafter, vLLM ngram).
- Verify in windows of 4–16 rows; window = anchor + drafts; acceptance from calibrated chances (basalt draft_policy).
- The same window machinery *is* your batching primitive (basalt's insight): a batch = union of segments; one graph
  per composition.
- Never change outputs: verify keeps greedy tokens bitwise; sampled paths use the drafter's proposal with
  speculative sampling (DecodeRequest::drawn_drafts pattern).
- Track `acc` (acceptance), `dl` (tokens/window) per request; adapt window length per request from the policy, and
  let a drafter with its own stop rule declare `own_window`.

### (7) The scheduler and server — boring on purpose

- Sessions = slots with affinity by session id (basalt's header list); requests match slots by longest shared
  prefix, then LRU.
- Chunked prefill (16–32K chunks) with CPU-share of experts; short reads (≤64 tokens) go through decode windows.
- Admission: refuse >slot context with a 400 naming the length; queue in arrival order.
- One stats page fed by `/metrics` + `/slots` + live logs: tok/s charts, acceptance, tier map, hardware power/thermals
  (basalt's stats page is the best UX in the collection).
- APIs: OpenAI + Anthropic chat completions, SSE streaming, logprobs, JSON-schema/grammar constraint (basalt
  grammar guard resamples one row under a mask — cheap and correct), structured tool forms per model dialect.

## 12.3 The performance checklist (measured, ordered by leverage)

1. **NVFP4/Q4 experts + group-scale layout** — 2–4× decode bytes.
2. **Speculative windows** — 1.5–2.3× decode (basalt tables).
3. **PDL everywhere on the decode chain** — free overlap of weight loads (basalt pdl2).
4. **CUDA graphs per batch composition** — kills launch overhead; positions staged per row.
5. **Prefix reuse** (radix/prefix cache + checkpoints) — big TTFT wins on chat/agent workloads.
6. **CPU pool for overflow experts with doorbell overlap** — turns RAM/file tiers from a stall into a pipeline
   (basalt; ~60% of prompt experts go to CPU during prefill).
7. **Fused epilogues** (SwiGLU in GEMM, RMS in pack, residual-in-GEMM) — each saves a full activation round-trip.
8. **Chunked prefill with decode interleave** — keeps decode alive under long prompts.
9. **Deterministic split-K with tickets** — correctness that also avoids atomic contention.
10. **Peer GPUs as expert tiers** — a 5060 Ti at 180 W as tier 1 is cheaper than it sounds (basalt measured rates).

## 12.4 The correctness harness — build it before the kernels

From basalt's culture (§2.13) and DeepInfer's batch-invariant work (Part 3), the minimum set:

1. **Kernel parity tests**: same math, different launch shapes → bitwise equal.
2. **Batch identity**: N sessions batched → each equals its solo run, greedy, bitwise; in order, reverse, pairs.
3. **Spec identity**: drafted output == plain output, greedy, bitwise (all repos with spec guarantee this).
4. **Quant provenance**: every pack conversion re-verified by re-rounding; per-tensor RMS error recorded.
5. **Probe**: per-path rate measurements (H2D, tier latencies, kernel microbench) so every default is a measurement.
6. **CLI identity across commits** (basalt runs this in CI against fixtures).

## 12.5 Build order (what to implement, week by week)

1. Pack converter + loader + memory plan (mmap, pinned staging, one-pass placement) — *you can't tune what you can't load.*
2. Solo decode loop, GEMV kernels, sampling — measure tok/s day 3; it should already beat naive torch.
3. Prefill GEMM + chunked prefill; measure pp/t (prompt tokens/sec) vs s.
4. KV paging + int8 KV; long contexts.
5. Attention via FlashAttention/FlashInfer; wire your segment/block tables.
6. Speculative windows + policy + identity tests.
7. CUDA graphs + PDL.
8. MoE tiering + CPU pool + doorbells (if MoE models matter to you).
9. Prefix cache + session affinity + checkpoints.
10. Server polish, stats page, grammar guard, vision if needed.

Each stage is independently shippable — that is the point of the seams.

## 12.6 What NOT to build

- **A general model hub** (unless that *is* your product): vLLM's breadth is why its per-model paths are slower than
  basalt's dedicated ones on the same GPU.
- **Your own flash attention first**: borrow; write only what no library does (recurrent layers, MLA variants,
  spec-verify fused attention).
- **Runtime requantization**: convert once, verify, ship (basalt's discipline).
- **A scheduler that guesses**: instrument first (basalt's dm_stat, probe, done-line stats are the model to copy).
- **Non-deterministic reductions** you didn't choose: atomics in split-K or router ties will quietly break your
  identity tests later (basalt chooses fixed orders everywhere; DeepInfer sells batch-invariance as a feature).

---


# PART 13 — INTEGRATION GUIDE: EXACT REUSE SURFACES

This part is the practical answer to "how do I integrate all of it?" — what each repo actually exposes, the data
formats you can hand between them, and three concrete recipes for combining pieces.

## 13.1 The reuse surface of each repo (verified)

| Repo | What you can actually reuse | How | Caveat |
|---|---|---|---|
| **llama.cpp** | `llama.h` C API (simple `llama_init_from_file` → `llama_decode` → `llama_sampler`), GGUF files, quantization code, CUDA/CPU kernels | compile `libllama` or copy `ggml/src/ggml-cuda/*.cu` kernels | kernel code is GPL-licensed upstream; copying requires honoring license (basalt's MMQ is a llama.cpp-derivative) |
| **basalt** | the adapter concept (`adapter.hpp`), the batching design (`batch_driver.hpp`, `window_segs.hpp`), `.basalt` pack format + converter, PDL header, sampler/Philox, BPE tokenizer | C++ header-level; the engine is a standalone binary driven by a line protocol (not a library) | sm_120-only kernels; model-specific paths; license MIT but GGUF-derived code inside has its own terms |
| **DeepInfer** | C++ `Scheduler`/`Sequence`/block-manager via pybind (`deepinfer._C`), TileLang kernel ops (drop a `xxx_tl` into `tilelang_ops/{cuda,asc}` + wrapper + test), EPLB, ZOS correction kernels, structured-output matcher | Python API `LLM.generate` / `LLMEngine.add_request+step`; env-var config surface in `environ.py` | one model architecture; KV store + disaggregation are *not* shipped |
| **BitNet** | I2_S/TL1/TL2 kernels + ggml fork patch, converter, per-shape codegen | build with the llama.cpp fork; `run_inference.py`/`run_inference_server.py` wrappers | the fork submodule is not in this snapshot; you need it for glue |
| **Strata** | the `--serve` line protocol (language-agnostic!), GGUF + `.strata` formats, the HIP/Metal/SYCL compat shim pattern, the Python server (OpenAI/Anthropic/MCP/Prometheus) | spawn `<engine> --serve`, speak `GEN/T/DONE/BGEN/BT/...`; or lift `serve/` wholesale | product-grade complexity; env-var knob explosion |
| **airllm** | the hook-based streaming pattern (`AirLLMBaseModel`), sharded safetensors layout, `MmapEmbedding`, NF4/8-bit transport quant | `AutoModel.from_pretrained(...)` then standard `generate` | no kernels; slow by design |
| **vLLM** | `LLM`/`AsyncLLM` Python API, `VllmConfig`+`Executor`+`EngineCore` embedding, KVConnector API, importable custom ops (`reshape_and_cache`, `cutlass_scaled_mm`, `marlin_gemm`, `moe_align_block_size`), Triton attention/sampling ops | pip package; in-process `InprocClient`; subclass connectors/quant methods | big dependency; V1 internals move fast (paths from older docs are stale) |
| **SGLang** | `Engine`/`async_generate`, `BasePrefixCache` (register via `register_radix_cache_backend`), `register_attention_backend`, `FutureMap`, `PrefillBudget`, `SamplingPipeline`, `RadixAttention` layer, Triton MoE | Python API + OpenAI server + pluggable registries | refactored tree moves classic paths; line numbers drift |

## 13.2 The formats that actually interoperate

```
HuggingFace safetensors ──convert.py──▶ GGUF ──convert.py──▶ .basalt / .strata
                                         │
                                         └──▶ airllm per-layer shards (safetensors + .done)
```

- **GGUF is the lingua franca**: llama.cpp, basalt (reads GGUF *in place* inside its pack via `VirtualGguf`), Strata
  (GGUF packs), BitNet (fork GGUF with I2_S/TL types), airllm (its shards are safetensors, but its tokenizer comes
  from GGUF/safetensors). If you build one converter, build it to GGUF first.
- **The quant names mostly agree**: Q4_K/Q6_K/Q8_0/IQ* are ggml types with shared block layouts and codebooks; basalt
  reads them with its own kernels but the *bytes* are compatible. NVFP4 is the new shared frontier: basalt
  `NVFP4_PLANES`, DeepInfer's MXFP8/FP4 KV + DeepGEMM W4A8, vLLM's nvfp4/modelopt methods, Strata's NVFP4 packs,
  llama.cpp's nvfp4 type — all E2M1+scale, but **plane/swizzle layouts differ**; conversion, not pointer reuse.
- **Per-shape kernel codegen is a format too**: BitNet's TL1/TL2 kernels are generated for (m,k) shapes; the
  pre-generated `preset_kernels/` are the "binary" — integrating BitNet means integrating its codegen pipeline.
- **Conversation/session state formats are engine-specific** (basalt checkpoints, Strata session files, vLLM KV
  connectors) — no interop; if you need portability, persist *tokens* and replay.

## 13.3 Recipe A — fastest path to a working engine (weeks, not months)

1. Take **ggml/llama.cpp** as your kernel backend (Part 9): `llama_decode` handles all kernels and quant formats;
   gguf conversion is solved.
2. Take **vLLM's scheduler design** (Part 7) as your Python-side model: one token budget, prefix-hash cache, PagedAttention
   via `vllm._custom_ops.reshape_and_cache` + FlashInfer.
3. Take **basalt's adapter.hpp** (Part 2.5) as your model seam and encode the same row-invariance contract from day one.
4. Verification: steal basalt's three identity gates (§2.13), DeepInfer's batch-invariance test (§3.8).
This gives you a correct, general engine; optimize the hot path later by swapping in your own GEMV/GEMM.

## 13.4 Recipe B — fastest path to a *fast* engine for one GPU + one model family

1. Copy basalt's **plan-then-place loader** + pack converter (§2.3, 2.16); quantize once to its Q6_K/NVFP4 layouts.
2. Implement the **decode GEMV** (§2.8) and **window_gemm** (§2.8b) contracts first; PDL-chain them (§2.12).
3. Implement the **MoE tail** with GPU-side tier decisions + CPU doorbell pool (§2.7, 2.17–2.18); measure with `dm_stat`.
4. Add **CUDA graphs per composition** and a verified **speculative window** (§2.20); the window is also your batch.
5. Borrow **vLLM's KV manager** algorithms (hash-chain prefix cache + CoW + fences) if you need long shared prompts.
6. Borrow **Strata's compat shim** (§5.9) only when you must ship a second backend; it costs stub files and testing.
7. Ship the **quality gate** (§2.15) and the honest docs culture (§14).

## 13.5 Recipe C — hyperscale serving (thousands of GPUs)

1. Start from **DeepInfer's engine** (Part 3) — it *is* a production scheduler; note that you must build the KV store
   and load balancers the open-source slice omits (§3.1).
2. Take **SGLang's RadixAttention** (Part 8) for prefix-heavy agent traffic if DeepInfer's hash-chain cache is not enough.
3. Take **vLLM's KVConnector** interface (§7.3) for the P/D transfer and external KV store — it is the most
   developed open plug-in point in the collection.
4. Take **DeepInfer's batch-invariance checklist** (§3.8) for RL/eval reproducibility.
5. Take **Strata/vLLM's observability** (stats page, Prometheus, per-tier maps) — at scale, measurement *is* the engine.

## 13.6 What does NOT integrate

- **Do not share KV caches between engines** — formats, block sizes, page layouts, and RoPE conventions differ.
- **Do not mix quant kernels across engines by pointer**: codebooks and scale-plane layouts differ even when the
  format name matches (e.g. basalt's NVFP4_PLANES vs DeepInfer's token-interleaved MXFP8 KV).
- **Do not transplant a scheduler without its fences**: vLLM's CoW safety depends on `sched_step_seq` fences; DeepInfer's
  ZOS depends on GPU-side stale-metadata correction; copying only the batch loop breaks correctness.
- **Do not reuse a chat template parser blindly**: every repo ships its own tool-call/reasoning repair rules (Strata's
  OutputParser family is the most complete) — they are model- and client-specific.

## 13.7 The interface you should define in *your* engine

Synthesizing the seams that worked in all eight repos:

```cpp
// model seam (basalt-style, one adapter per family)
virtual Result decode_window(const DecodeRequest&) = 0;  // rows = anchor + drafts
virtual Result prefill_chunk(const PrefillRequest&) = 0;  // chunk + progress callbacks
virtual Result decode_batch(ModelSession**, const DecodeRequest**, int n) = 0;

// engine seam (vLLM/DeepInfer-style)
schedule() -> Batch{ token_budget, block_tables, drafts }   // with fences
execute(Batch) -> Logits                                   // on device, graphs
sample(Logits, SamplingParams) -> Tokens                    // counter-based RNG
update(Batch, Tokens) -> void                               // commit + rollback

// storage seam (vLLM KVConnector / DeepInfer PD stubs / Strata session files)
match_prefix(tokens) -> cached_blocks
save_checkpoint(pos) -> pinned_bytes
restore_checkpoint(bytes) -> void
```

Keep those four seams narrow; every repo in this collection proved that everything else (kernels, tiers, drafters,
API surfaces) can then be replaced independently.

---


# PART 14 — THE VERIFICATION CULTURE

The most transferable thing in this collection isn't a kernel — it's the *habit* of proving that optimizations didn't
change the answer. Every repo that ships speed tricks also ships a way to check them; the best ones publish the
numbers alongside the hardware used.

## 14.1 The verification ladder (assembled from all eight repos)

| Level | Test | Who does it | What it catches |
|---|---|---|---|
| 0 | **Unit / kernel parity** | basalt (`<model>_kernels_parity`), DeepInfer (per-kernel tests, CPU-oracle in SYCL), vLLM (Triton op tests), BitNet (perplexity round-trip RMSE <0.1) | a dequant table or tile boundary is wrong |
| 1 | **Load/format identity** | basalt `--verify` (re-rounds every tensor, compares bytes + SHA), Strata's hash-bound session files, airllm's streaming-vs-full-load token check | a wrong offset that decodes to a *plausible* weight (basalt's explicit phrase) |
| 2 | **Window invariance** | basalt: verify window T=1 vs T=3/7, 5,100/5,100 rows bitwise identical; DeepInfer: golden teacher-forced rows byte-identical | speculation changes results |
| 3 | **Batch identity** | basalt `--diag-batch-check` (1–3 rows, order/reverse/pairs, bitwise), `tools/batch_identity.py` (1/2/4/8 slots), DeepInfer `test_batch_invariant.py` (batch 64 vs singly: tokens + logprobs + top-k identical), Strata's `batch_identity.py` | per-row results leak across batch composition |
| 4 | **Quant quality gate** | basalt: paired KLD/top-1 with 95% CI against BF16 (100 chunks; per-stage table), BitNet: perplexity, Strata: KL + top-1 tables, Qwen quality gate | the fast quant is silently worse |
| 5 | **Accuracy / perplexity regression** | DeepInfer offline PPL with golden baselines, Strata AIME/GPQA/HLE harness, BitNet perplexity tests, airllm streaming-vs-full reference | end-to-end quality drift |
| 6 | **Service identity & throughput** | basalt CLI identity across commits + honest ABBA throughput tables, Strata's documented defaults/reversals, vLLM/DeepInfer benchmark scripts | a "faster" default that isn't, or changes output |

## 14.2 The golden rule: *bitwise identity for lossless paths, KLD for lossy ones*

The two kinds of check must never be confused:

- **Bitwise** — basalt's drafting (275/275 prompts, 62,271/62,271 logit rows bit-identical); DeepInfer's
  batch-invariance; the two-stage bit-plane head is *provably* lossless. Here "close enough" is a bug.
- **Statistical** — quant packs: basalt reports e.g. Q6_K dense at −0.0059 KLD [−0.0074, −0.0043] vs Q8_0, top-1
  +0.55 points; Strata's k8v4 KV at 23% less memory but measurable perplexity cost; route-tail-skip at KL 0.0126.
  Here you price the approximation and publish the interval with the hardware.
- **Explicitly lossy flags are *named in warnings*** — basalt's `--relaxed-drafting`, `--route-prior`,
  `--route-tail-skip` each print a start warning and are refused by community benchmark rows; Strata reverted
  route-tail-skip to off after measuring it. Silent approximation is the one unforgivable sin in these trees.

## 14.3 The measurement discipline worth stealing

1. **Every default names its hardware** — basalt's docs: "RTX 5090 at 400 W and RTX 5060 Ti at 180 W, 128 GB RAM";
   Strata: "RTX 5070 12 GB, engine 0.1.26"; DeepInfer's decode-perf curve is *measured at startup on your machine*.
2. **ABBA alternation** for throughput comparisons (basalt and Strata) — warm-up and drift don't become the result.
3. **Paired measurements with confidence intervals** (basalt's KLD gates) instead of two unrelated runs.
4. **Self-probing** — basalt `PROBE rates` measures PCIe/HBM/RAM/CPU-expert paths at startup; Strata's
   `probe_pcie_h2d_gbps` takes the fastest of four bursts; DeepInfer's `profile_decode_perf` fits the decode curve
   used by the confidence scheduler. Plans are made from measurements, not guesses.
5. **Flag odd numbers** (basalt AGENTS.md rule) — "size against speed, run-to-run spread, earlier numbers" — a result
   that doesn't make physical sense is either a bug or a discovery; never just report it.
6. **Don't report unproduced measurements** (basalt AGENTS.md) — mark reading-only findings as *unconfirmed static
   analysis*. This document follows that rule (its `*(doc)*` and `*(verified)*` tags).
7. **Fail closed on layout doubt** — basalt's 19-field index parse refuses malformed rows ("a wrong offset decodes to
   a plausible weight"); `verify_slot` memcmps a cache slot readback; the file format carries SHA-256 per section.

## 14.4 The ZOS/batch-invariance test as a design constraint

DeepInfer's `test_batch_invariant.py` runs the same prompt in a batch of 64 and singly and compares tokens, logprobs,
top-token ids and top-logprobs. To pass it they had to: force deterministic DeepGEMM/TileKernels split-K, disable the
fused mega attention in the prompt engine, keep FlashMLA's `enable_batch_invariant`, annotate reduction orders in
TileLang, disable multi-reduction MoE combine, and make sampling one-CTA-per-row. The test therefore *drove the kernel
design*. This is the deepest lesson in the collection: **put the identity gate in CI before you write the fast kernel**;
then the fast kernel must earn its place by passing the gate.

basalt's equivalent is `tools/check_model_layering.sh` + `--diag-batch-check` + `batch_identity.py` + kernel parity
tests + `--quality` KLD gate — a similar stack, grown organically around a different set of tricks.

## 14.5 What's still hard (honest limits)

- **Concurrent requests remain order-dependent under adaptive tiers**: basalt documents that a slot decoding beside
  others can part from its solo tokens after a few dozen tokens when experts are in RAM (batching.md:208-211); the
  batch check proves it bitwise only with tiers pinned. Identity across *arbitrary* concurrency + adaptive placement
  is not claimed by anyone here.
- **Seeded sampled outputs can differ with window width** (basalt precision doc:155-156) — the random draw position
  changes. Deterministic sampling is defined *per position*, not per relative window index.
- **Some fast paths are explicitly not identity-checked**: Strata's KVA approximation, lossy routing flags, bnb NF4
  transport quantization, vLLM's mixed quant methods — they are priced statistically, not bitwise.
- **GPU/CPU tier mixing changes last bits** (basalt precision doc:43-45: CPU experts round ~1% of a layer's routed
  output differently) — same pack, different hardware placement, different last bits.

These are not failures; they are *documented boundaries of the guarantee* — the sign of a mature verification culture.

## 14.6 Your minimum harness (copy this on day one)

```
1. kernel parity: same math, different launch shapes → bitwise
2. pack verify:   SHA + re-round every tensor from source
3. spec identity: --spec 0 vs --spec N, greedy, bitwise; logit rows bit-identical
4. batch identity: 1/2/4/8 slots, greedy, each equals solo, bitwise
5. quant gate:    paired KLD/top-1 with CI vs BF16 reference, on named hardware
6. probe:         measure H2D, HBM, RAM, CPU-expert paths; seed plans from it
7. CLI identity:  tokens across commits on fixed fixtures
8. honesty:       warn on every lossy flag; refuse lossy runs in community benchmarks
```

Build these *before* the fourth kernel, and every later optimization has a safety net.


# APPENDIX A — FILE MAPS

Paths are relative to each repo root. Only the engine-relevant subtrees are listed.

## A.1 basalt (`basalt-main/basalt-main`)

```
CMakeLists.txt                     build: sm_120 only, CUDA 13, per-model options
include/basalt/
  model/adapter.hpp                 THE model seam (ModelAdapter/ModelSession/LoadedModel)
  model/{batch_driver,batch_window,batch_check}.hpp   batching primitives
  core/model_format.hpp             .basalt container: magic, header, sections
  core/loader.hpp                   LoadPlan/LoadItem/Conv — plan-then-place
  core/{vmm,pinned,ram_load,weights,model_file}.hpp    memory hierarchy
  core/{expert_cache,expert_tier,expert_source,peer_experts,tier_policy}.hpp
  core/{elastic_kv,conversation_cache,conversation_store,checkpoint_transfer,graph}.hpp
  kernels/pdl.hpp                   programmatic dependent launch wrappers
  kernels/{s_gemv,bf16_gemv,dense_ops,gqa_attn,window_gemm,sampler,...}.hpp
  kernels/cpu/{pool,expert,iq_avx2,nvfp4_avx2,kq_avx2,...}.hpp
  models/qwen4exp/kernels/*.hpp     QSA/GDN/GR/PLE/MoE/head kernel contracts
  models/qwen4exp/decode/*.hpp      layer, kv_arena, verify, mtp
  program/{options,auto_plan,probe_*}.hpp
src/
  program/serve/{decode_loop.hpp,batch_round.cpp,session_engine.cpp,protocol.cpp,request_*.cpp}
  program/tokenizer/bpe.cpp, grammar/*
  models/{qwen4exp,deepseek41,hy4flash,inkling2,qwen35}/ — per-model code + kernels/
  kernels/cuda/*.cu, kernels/cpu/*.cpp
  prefill/mmq/ (mma, mmq, load_tiles, quantize, instances/*), prefill/*.cu
  core/{loader,weights,expert_*,vmm,pinned,ram_load,prompt_stage,checkpoint_*}.cpp
  spec/{controller,draft_policy,suffix_drafter}.cpp
  vision/*                          own encoder + NVDEC video
serve/                              Python server (OpenAI/Anthropic, SSE, stats page)
tools/convert/convert.py            deterministic pack converter + --verify
docs/{design/batching.md,model-file.md,running.md,precision/*,DETAILS-like docs}
```

## A.2 DeepInfer (`DeepInfer-main/DeepInfer-main`)

```
csrc/engine/{scheduler.hpp,mtp_varlen.hpp,sequence.hpp,block_manager.hpp,zos.cpp,
             prepare_sample.cpp,input_metadata/prepare_tensor_input_v4.cpp,pybind_*.cpp}
deepinfer/
  entrypoints/llm.py                LLM façade
  engine/{llm_engine.py,arg_utils.py,engine_type.py}   step loop, PD stubs
  worker/{worker.py,model_runner.py,cache_engine.py,dflash_cuda_graph_runner.py,base.py}
  model_executor/
    models/{deepseek.py,deepseek_vl.py,decoder_layer.py,v4_modules/*,mtp/dflash.py}
    layers/tilelang_ops/{ops.py,cuda/*,asc/*}          custom kernels (one switch)
    layers/{sampler.py,attention_backend.py}
    eplb/{__init__,policy,shuffle}.py
    parallel_utils/{parallel_state,userbuffer}.py
    input_metadata/{input_metadata.py,yoco.py,dflash.py}
  structure_output/                 XGrammar matcher
  ve/, npu_ops/, platform.py, environ.py, sampling_inputs.py
vendor/{FlashMLA,DeepGEMM,DeepEP,DeepSelect}           submodules
doc/inference_deployment_qa.md       what the release omits (KV store, LB)
examples/offline_inference.py, examples/_launch.py
```

## A.3 BitNet (`BitNet-main/BitNet-main`)

```
src/ggml-bitnet-mad.cpp              I2_S quantizer + AVX2/NEON GEMV variants
src/ggml-bitnet-lut.cpp              TL1/TL2 mul_mat orchestration, workspace
include/{ggml-bitnet.h,bitnet-lut-kernels.h,gemm-config.h,kernel_config.ini}
utils/codegen_tl1.py, codegen_tl2.py per-shape kernel generators
utils/convert-hf-to-gguf-bitnet.py   absmean + I2_S/TL1/TL2 packing
utils/{tune_gemm_config.py,e2e_benchmark.py,test_perplexity.py}
preset_kernels/<model>/              pre-generated LUT kernels
gpu/{model.py,generate.py,bitnet_kernels/bitnet_kernels.cu,pack_weight.py}
run_inference.py, run_inference_server.py   llama.cpp fork wrappers
setup_env.py                         download→convert→codegen→cmake
```

## A.4 Strata (`Strata-main/Strata-main`)

```
engine/src/program/generate.cpp      engine main + line protocol + serial/batch loops
engine/src/core/{verify.cpp,layer.cpp,expert_source.cpp,expert_cache.cpp,mtp.cpp,
                 dflash2.cpp,session.cpp}
engine/src/prefill/{prefill.cpp,moe_fused_iq.cu,gdn_chunk.cu,gemm.cu,...}
engine/src/kernels/cuda/*.cu         63 CUDA/HIP kernels; hip/ + per-model HIP trees
engine/src/{qwen35/,hy4flash/,inkling2/,split/}  the five engine variants
engine/include/strata/
  core/{geometry,verify,expert_source,expert_cache,mtp,dflash2,arch_defaults}.hpp
  kernels/{qsa,gdn,gr,ple,s_gemv,native_mmvq,kv_stream,sampler}.hpp
  quant/strata-quant-common.h        full GGUF + NVFP4 block list
  platform/hip_compat/strata_hip.h   wave32 contract inside wave64
engine/metal/                        MSL kernels + metal_compat + generated stubs
engine/sycl/                         49 migrated .dp.cpp kernels (experimental)
terminal/serve/server.py             Python HTTP server (OpenAI/Anthropic/MCP/Prometheus)
terminal/strata.py, strata_cli/, strata_control/   CLI + update control plane
docs/DETAILS.md (1,804 lines), HOW_IT_WORKS.md, QUANTS.md
```

## A.5 airllm (`airllm-main/airllm-main`)

```
air_llm/airllm/
  airllm_base.py                    meta-device + forward-hook streaming engine
  utils.py                          sharding, clean_memory, bnb compress, mmap table
  auto_model.py                     architecture dispatch
  airllm_qwen4_exp.py, airllm_kimi_k3.py, ...   per-model name maps
  airllm_llama_mlx.py                manual MLX layer loop
  persist/safetensor_model_persister.py
  airllm_lora.py, chunked_ce.py, lora_linear.py
```

## A.6 vLLM (`vllm-main/vllm-main`)

```
vllm/v1/engine/{core.py,async_llm.py,output_processor.py,detokenizer.py,llm_engine.py}
vllm/v1/core/sched/{scheduler.py,async_scheduler.py,request_queue.py}
vllm/v1/core/{kv_cache_manager.py,kv_cache_utils.py,block_pool.py,
              kv_cache_coordinator.py,single_type_kv_cache_manager.py}
vllm/v1/worker/{gpu_worker.py,gpu/{model_runner.py,block_table.py,
              attn_utils.py,cudagraph_utils.py,sample/*,spec_decode/*}}
vllm/v1/attention/{backends/*,ops/prefix_prefill.py,ops/triton_decode_attention.py}
vllm/model_executor/layers/{quantization/*,fused_moe/*}
vllm/model_executor/kernels/linear/{scaled_mm/*,mixed_precision/*}
vllm/entrypoints/{llm.py,openai/*,launchers/api_server/*}
vllm/config/{vllm,cache,scheduler,speculative,compilation}.py
csrc/                               CUDA extension ops (reshape_and_cache, cutlass_scaled_mm, ...)
```

## A.7 SGLang (`sglang-main/sglang-main`)

*(see Part 8 for the detailed verified map)*
`python/sglang/srt/`: `entrypoints/`, `managers/`, `mem_cache/`, `layers/attention/`, `layers/sampler.py`,
`layers/moe/`, `layers/quantization/`, `speculative/`, `model_executor/`.

## A.8 llama.cpp (`llama.cpp-master/llama.cpp-master`)

*(see Part 9 for the detailed verified map)*
`ggml/src/ggml-cuda/` (kernels), `ggml/src/ggml-cpu/` (CPU vec_dot + quants), `src/` (llama contexts/models/sampling),
`tools/server/` (HTTP server), `tools/bench/`, `convert_hf_to_gguf.py`, `gguf-py/`.

---


# APPENDIX B — GLOSSARY

**Acceptance rate (`acc`)** — drafts accepted over drafts offered in speculative decoding. basalt reports it per request and per draft position.

**Adaptive tier** — basalt's expert-cache policy: decayed routing counts rank experts; the most-routed non-resident experts swap into VRAM in fixed-size rounds between decode windows.

**Block table** — vLLM's per-request array mapping logical KV positions → physical KV blocks; the data structure that makes KV cache paged.

**Chunked prefill** — splitting a long prompt into chunks so decode batches interleave with prefill work (vLLM V1, SGLang, DeepInfer, basalt 16–32K chunks).

**CUDA graph** — a captured kernel sequence replayed with one launch. Decode steps are captured per batch size/composition to eliminate per-kernel launch overhead.

**Continuous batching** — the scheduler admits/evicts requests to the running batch every iteration instead of waiting for a whole batch to finish (vLLM/SGLang; llama.cpp server slots; basalt rounds).

**CP / DP / EP / TP** — context, data, expert, tensor parallelism. DeepInfer: attention DP / balanced CP, MoE EP + EPLB.

**DAnthom (`dl`)** — basalt's "tokens per window": accepted tokens per verify window over a whole request; tends to 1.0 as slots fill.

**Doorbell ring** — basalt's mapped-memory ring (`DmRing`) published by the GPU's route kernel and consumed by CPU pool workers / peer cards; the persistent MoE kernel waits on it.

**DSpark / MTP / DFlash 2 / DFly2** — drafter models: MTP = multi-token-prediction layer (one extra forward layer); DSpark = DeepSeek's drafter (feature rows + confidence scheduling); DFlash/DFly2 = per-model drafters in basalt's collection.

**EAGLE** — SGLang/vLLM speculative family: draft with a small head that reads the target's features, verify with tree attention.

**EPLB** — expert-parallel load balancer (DeepInfer): redistributes experts across EP ranks by observed load.

**Engram / PLE** — per-token side tables read from storage during the forward (basalt: Engram rows for Hy4/DeepSeek; PLE = n-gram pseudo-lookup embedding for Flash-Next, ~102 GB, mmap-resident in airllm).

**GDN (Gated DeltaNet)** — linear-attention recurrent layer family (Qwen3.8-Flash-Next, Qwen3.5): state is a matrix updated per token; kernels keep per-session recurrent state + convolution rings.

**GGUF / Q4_K / Q6_K / Q8_0 / IQ4_XS …** — llama.cpp's container + quant family: k-quants use super-blocks (scales+mins per sub-block, quantized scale scales); IQ quants add non-linear codebooks (e.g. IQ4_NL) and importance-based layouts.

**MLA** — multi-head latent attention (DeepSeek family): K/V compressed into a low-rank latent per token; kernels decode latent → per-head K/V or attend in latent space with an indexer.

**MMQ / mmvq** — llama.cpp's two GEMM paths: `mmq` = quantized-A × quantized-B tensor-core GEMM for prefill; `mmvq` = dequant-B × Q8_1-A vector kernel for decode.

**MoE union** — the set of distinct experts touched by a batch's rows; grows sub-linearly per row and dominates expert-tier cost (§1.3).

**NVFP4 / E2M1 / UE4M3 / MXFP8** — 4-bit float formats: E2M1 codes (4-bit values), UE4M3 unsigned exponent scales per 16 values, MXFP8 = E4M3 codes with E8M0 scales per 32. basalt's `NVFP4_PLANES` lays these out for TMA.

**PDL (programmatic dependent launch)** — CUDA 12+ feature: a kernel launched with `cudaLaunchAttributeProgrammaticStreamSerialization` may start while its predecessor finishes; correctness by `griddepcontrol.wait` before reading predecessor outputs; weights may be staged before the wait.

**PagedAttention** — vLLM's name for paged KV attention: attention over non-contiguous physical blocks via block tables.

**Prefix cache / RadixAttention** — reusing KV of shared prefixes across requests: SGLang stores the radix tree over token ids; vLLM V1 hashes block chains; basalt checkpoints conversations.

**Prompt-lookup / suffix drafting** — filling speculative windows from repeats found in the context itself (no draft model needed); basalt `suffix_drafter`, default 3 rows.

**PPL gate / quality gate** — basalt's KLD/perplexity checks of a quant pack against a BF16 reference.

**QSA** — query-sparse attention (Qwen3.8-Flash-Next layers): INT8 K/V cells + an indexer that pools keys and selects the cells attention reads; basalt implements indexer/select/attend kernels.

**Row invariance** — basalt's contract: a row's results depend only on its own data, not on how many rows share the launch — what makes batched/solo identity bitwise.

**Speculative sampling** — accepting drafts against the target distribution so drafted output matches plain sampling exactly (chance-based keep/reject).

**Split-K with tickets** — deterministic partial-sum reduction: per-tile tickets mark completion, partials added in slice order (basalt window_gemm workspace).

**SWA** — sliding-window attention; "SWA bounded replay" (DeepInfer) bounds decoder prefill work to a kept suffix of the window.

**TMA** — Tensor Memory Accelerator (Hopper/Blackwell): hardware bulk-tensor copies with swizzle; used by basalt's NVFP4 GEMM and DeepGEMM.

**Verify window** — the rows (anchor + drafts) verified in one forward pass; basalt caps at 8–16 rows (model-dependent).

**VMM** — CUDA virtual memory management (`cuMem*`); basalt uses it for expert arenas that resize without moving.

---


---
*End of document. Built from line-level reading of all eight source trees; claims tagged (verified) were read directly in source, (doc) come from each repository's own documentation.*
