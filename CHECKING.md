# THE CHECKING MANUAL
### Every feature, kernel, method and measurement worth checking — in an engine or a fork

Companion to `REVERSE_ENGINEERING.md`. This file is a **checklist, not documentation**: each item says *what to check*,
*how*, and *what passing looks like*. Tick boxes are for your own runs. Source paths refer to the eight repos in
`C:\Users\uchih\rea\` unless your engine is named; adapt the check to your implementation.

Mark each item: **[ ]** not run · **[x]** passed · **[!]** failed · **[n/a]** not applicable.
Record hardware, build commit, configuration and date next to every performance result.

---

## C0. Environment and baseline — do this first

- [ ] **C0.1** Record exact GPU: model, compute capability, SM count, clocks, VRAM, peak bandwidth, peak FP32/INT8.
  *Pass:* a one-line hardware string you can paste next to every number.
- [ ] **C0.2** Record exact build: engine commit/tag, compiler version, CUDA/toolkit, flags, quantizer version.
- [ ] **C0.3** Record reference build: llama.cpp commit `e412c6f` (your case), vLLM/SGLang version, launch flags
  (`-ngl 99`, thread count, batch/context sizes), repetitions and warm-up policy.
- [ ] **C0.4** Fix the comparison protocol: same model file, same quant, same prompt set, same seed, same batch sizes,
  same context lengths, ABBA alternation, ≥3 repetitions, report median and spread.
  *Pass:* differences smaller than the run-to-run spread are called noise, not improvements.
- [ ] **C0.5** Establish the numerical reference: load the same weights in llama.cpp and dump per-layer logits or a
  fixed token sequence on a short deterministic prompt.
  *Pass:* a golden artifact exists before any optimization work starts.
- [ ] **C0.6** Confirm the machine: if the test box has no GPU, all kernel claims are static analysis only; run the
  profiler checks on the GPU machine and never report unproduced numbers.

---

## C1. Weight formats and conversion

For every quant type your engine claims, check the block contract:

- [ ] **C1.1** `Q4_0`: 32 values / 18 B (fp16 `d` + 16 nibbles), decode `(nibble − 8) × d`.
- [ ] **C1.2** `Q4_1`: 32 / 20 B (`d`, `m` + nibbles), `d·q + m`.
- [ ] **C1.3** `Q5_0` / `Q5_1`: 32 / 22 B and 24 B (high-bit plane), correct 5-bit recombination.
- [ ] **C1.4** `Q8_0`: 32 / 34 B (`d` + int8[32]); `Q8_1`: 36 B with `ds = (d, d·Σq)`.
  *Pass:* the precomputed sum is actually used to subtract the code offset in the dot.
- [ ] **C1.5** K-quants `Q2_K`…`Q6_K` (`ggml-common.h:298-368`): 256-value super-blocks, 6-bit packed scales/mins,
  sub-block sizes 16/32/64; check `get_scale_min_k4` bit unpacking exactly.
- [ ] **C1.6** `Q8_K`: 256 / 292 B (`float d`, `qs[256]`, `bsums[16]`); verify bsums are used for the min term.
- [ ] **C1.7** `IQ4_NL` (**your current case**): 32 values / 18 B, fp16 `d` + 16 nibbles, nonlinear codebook
  `{−127,−104,−83,−65,−49,−35,−22,−10, 1,13,25,38,53,69,89,113}` (`ggml-common.h:1120`).
  *Pass:* table is byte-exact; no requantization; no IQ4_XS indexing reused.
- [ ] **C1.8** Other IQ grids (IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS): grid/scale/sign tables match ggml verbatim.
- [ ] **C1.9** `MXFP4` (17 B/32, E8M0 scale) and `NVFP4` (36 B/64, E2M1 codes + four UE4M3 scales); check plane
  layout and scale indexing against the consumer kernel, not just the file bytes.
- [ ] **C1.10** `TQ1_0/TQ2_0` ternary (256-value blocks) if claimed.
- [ ] **C1.11** Every block struct has a `static_assert` or equivalent size check in your source; wrong padding
  silently decodes to plausible weights.
- [ ] **C1.12** Conversion is deterministic and reproducible: same source → byte-identical output + SHA-256.
- [ ] **C1.13** `--verify` equivalent: re-round every tensor from source and compare bytes (basalt `tools/convert/convert.py`).
- [ ] **C1.14** Per-tensor perplexity/error record exists for every lossy conversion (basalt `docs/precision/*`).
- [ ] **C1.15** Activation contract per type is explicit: 2-bit → Q8_0; IQ4_NL → Q8_0/Q8_1 (llama.cpp CPU
  `ggml-cpu.c:389-393`), not Q8_K; manifest `source_type` decides for legacy 4/8-bit (basalt `layer.cpp:126-130`).

---

## C2. Loader, memory placement and file formats

- [ ] **C2.1** GGUF header: magic/version/alignment/KV/tensor-info/data offset (`gguf.h:41-80`).
- [ ] **C2.2** `.basalt` container: 64 KiB header, 2 MiB-aligned sections, SHA-256 per section, magic `BASALTMF`
  (`model_format.hpp:37-59`); reader validates bounds and alignment before use.
- [ ] **C2.3** `.strata` container: magic, 4 KiB header frame, ZSTD manifest, SHA at `0x190`.
- [ ] **C2.4** Tensor index parsing fails loudly on malformed rows — "a wrong offset decodes to a plausible weight"
  (basalt `weights.cpp:183-195`, 19-field `sscanf` check).
- [ ] **C2.5** mmap/zero-copy load where supported: `MAP_SHARED` + `fadvise(SEQUENTIAL)` + `MAP_POPULATE`
  (llama.cpp `llama-mmap.cpp:704-755`); tensors point into the mapping (`llama-model-loader.cpp:1796-1825`).
- [ ] **C2.6** Plan-then-place: all destinations decided before any byte moves; one pass over the file
  (basalt `loader.hpp:1-17`, `loader.cpp:479-747`).
- [ ] **C2.7** Card-sweep ordering: one GPU's bytes complete before the next begins; drive is slower than any card link.
- [ ] **C2.8** Pinned staging + double buffering with per-slot CUDA events; direct O_DIRECT path only when
  file/dst/length are all 4096-aligned and no conversion.
- [ ] **C2.9** Memory floors enforced before placement: VRAM reserve, RAM reserve, file-cache floor (basalt 4 GiB min).
- [ ] **C2.10** VMM arena: reserved VA range with segment map/unmap; addresses stay fixed so CUDA graphs survive resize.
- [ ] **C2.11** Scale planes widened to f32 at load; plane sizes come from one authoritative index, not re-derived.
- [ ] **C2.12** Startup progress is one total with per-target shares; result line names bytes and seconds per target.

---

## C3. The vec_dot / GEMV decode kernel — the highest-priority checks

This is your current problem area; work these in order.

- [ ] **C3.1** **Codebook access (IQ4_NL)**: `kvalues_iq4nl` accessed via `__byte_perm`/PRMT register shuffle
  (llama.cpp `vecdotq.cuh:34-79`) or a 16-byte shared table staged once per block (basalt `s_gemv.cu:41-45`).
  *Fail:* any `__constant__[code]`, global-array lookup, or branch chain in the inner loop. Basalt measured constant
  memory at **~2× the whole kernel** for divergent reads — your exact decode gap.
- [ ] **C3.2** **No hardware dp4a on sm_50**: software fallback must be the four-byte-extract multiply-add form
  (`common.cuh:801-807`); `__dp4a` works only on sm_61+.
- [ ] **C3.3** **__byte_perm availability**: PRMT exists on Maxwell — verify the trick is compiled for sm_50, not
  silently replaced by a table read.
- [ ] **C3.4** **Activation blocks**: Q8_0/Q8_1 32-element blocks; `d = amax/127`, int8 codes, `ds=(d,d·Σq)`
  (`quantize.cu:54-101`); quantize once per tensor per layer, never once per output row.
- [ ] **C3.5** **Scale application**: weight scale × activation scale applied *after* the integer dot, exactly once.
- [ ] **C3.6** **VDR mapping**: IQ4_NL `VDR=2` MMVQ / `4` MMQ (`vecdotq.cuh:1393-1394`); int-word loads, not
  per-nibble thread mapping.
- [ ] **C3.7** **Warp/thread table**: one block per output row; generic table 4 warps for 1–4 columns, 2 for 5–8
  (`mmvq.cu:469-484`); physical warp size used where required.
- [ ] **C3.8** **Fusion**: gate, bias, GLU and NVFP4 scales in the GEMV epilogue (`mmvq.cu:755-784`); no extra
  activation round trip.
- [ ] **C3.9** **Dispatch**: GEMV for ≤8 rows (generic threshold `mmvq.cu:444`); a separate tiled int8 SIMT path
  above that on Maxwell — dense MMQ is disabled on pre-DP4A (`mmq.cu:452-456`).
- [ ] **C3.10** **No PDL on sm_50**: `griddepcontrol` needs sm_90; use one captured graph per decode step instead.
  PDL checks (C11.4) apply only to sm_90+ machines.
- [ ] **C3.11** **Instruction budget**: count integer ops per four weights; llama.cpp's software dp4a is four
  multiplies + adds. A larger count means a bad dequant path.
- [ ] **C3.12** **Coalescing**: 18-byte IQ4_NL blocks are unaligned; verify read transactions with NCU, not by eye.
- [ ] **C3.13** **Occupancy**: small 5-SM card — check warps/SM and register pressure; low occupancy exposes HBM latency.
- [ ] **C3.14** **Parity**: compare the dot against `ggml_vec_dot_iq4_nl_q8_0` / `vec_dot_iq4_nl_q8_1` on random
  blocks before timing anything.

---

## C4. GEMM / prefill kernels

- [ ] **C4.1** Dispatch order reproduced (llama.cpp `ggml-cuda.cu:2535-2597`): FWHT → cuBLAS precheck → MMVF → MMF
  → few-row check → MMVQ → few-row MMQ → MMQ → FP8 → cuBLAS.
- [ ] **C4.2** Per-arch cutoffs in one place (`mmvq.cu:327-421`), measured not guessed; Blackwell Q2_K/Q3_K/Q4_K≤5,
  Q5_K≤6, Q6_K≤7; Orin K-quants ≤1.
- [ ] **C4.3** MMQ tiles: `I=256`, `J=8..128`, `TILE_NE_K=32`, `NWARPS=8` (`mmq.cuh`); correct for your arch.
- [ ] **C4.4** Stream-K: non-final tiles to `dst`, last tile to `tmp_fixup`, deterministic reduce (`mmq.cuh:678-687`).
- [ ] **C4.5** Tensor-core PTX: int8 `m16n8k32`, fp16 `m16n8k16` fp32-accum, TF32, block-scaled NVFP4 `m16n8k64`
  (`mma.cuh:1074-1313`) — only compile paths the hardware supports.
- [ ] **C4.6** Prefill +25% case: preserve the winning GEMM; verify any decode change doesn't touch it.
- [ ] **C4.7** Chunked prefill: `n_batch`/`n_ubatch` split (`llama-context.cpp:341-345`); rectangular token×sequence
  ubatches (`llama-batch.cpp:631-960`); no chunk splits an image.
- [ ] **C4.8** Prefix-cache hit path: hash chain, last token always recomputed, CoW copies fenced.
- [ ] **C4.9** NUMA/thread affinity and persistent threadpool; no per-step thread creation.

---

## C5. Attention kernels

- [ ] **C5.1** Decode: paged attention with split-K partials + LSE merge (vLLM Triton `triton_decode_attention.py:76+`).
- [ ] **C5.2** Prefill: varlen flash attention with `cu_seqlens_q`, block table, TMA strides (`flash_attn.py:1284`) or
  Triton `_fwd_kernel` (`prefix_prefill.py:124+`).
- [ ] **C5.3** KV write: `reshape_and_cache` block/offset math and FP8 scale handling (`csrc/cache_kernels.cu:266-333`).
- [ ] **C5.4** K layouts: `[block, head, head_size/x, block_size, x]`; V interleaved or standard; x-packing correct.
- [ ] **C5.5** GQA group mapping (`head // kv_group_num`) and correct head/tile bounds.
- [ ] **C5.6** Sliding-window start computed from sequence end; window-skipped blocks do not leak into softmax.
- [ ] **C5.7** Flash tile configs per head_dim/ncols/arch (`fattn-tile.cuh:60`); `HALF_MAX_HALF` instead of −inf.
- [ ] **C5.8** Quantized KV read paths (q4/q5/q8, int8 scale/32, q4_0 Hadamard, k8v4) decode correctly.
- [ ] **C5.9** Attention sinks and multimodal masks where claimed.
- [ ] **C5.10** Verify kernels for speculative multi-query rows (vLLM `_fwd_verify_kernel_stage1/2`).

---

## C6. KV cache correctness

- [ ] **C6.1** Slot allocation and free list; slot 0 reserved as CUDA-graph dummy (`sglang memory_pool.py:416-426`).
- [ ] **C6.2** Page-aligned allocation, partial-page fill order, generation counters for reuse guards.
- [ ] **C6.3** Prefix hashing: chained block hashes, salt/LoRA/multimodal extra keys, last-token recompute rule.
- [ ] **C6.4** Copy-on-write: source retained until the step fence passes; no stale reads.
- [ ] **C6.5** Offload/paging: authoritative copy vs read-through cache; no invalidation needed after rejected drafts.
- [ ] **C6.6** SWA rings/compression rings/backtracking bounds; state rings survive rollback.
- [ ] **C6.7** Conversation checkpoints: system prompt + last turn, pinning, D2H at link speed, restore parity.
- [ ] **C6.8** Context sweep: decode rate vs ctx 1/32/64/128 — if nearly flat, KV is not the bottleneck (your case).

---

## C7. Scheduler and batching

- [ ] **C7.1** One token budget equation: `num_computed_tokens` catching up `num_tokens_with_spec` (vLLM).
- [ ] **C7.2** Chunked prefill interleaved with decode; mixed batches when memory allows.
- [ ] **C7.3** Preemption: victim choice, rollback of in-flight tokens, re-enqueue ordering.
- [ ] **C7.4** Fences: deferred frees/copies released only after `processed_step_seq`.
- [ ] **C7.5** Admission: watermark, full-sequence gate, in-flight KV reservation deadlock guard.
- [ ] **C7.6** Overlap scheduling: two streams, delayed result queue, GPU relay of next-step inputs, 2-iteration
  tensor-lifetime pinning, deferred sampling (SGLang).
- [ ] **C7.7** Batch identity: each slot's greedy tokens equal its solo run at 1/2/4/8 slots, bitwise where claimed.
- [ ] **C7.8** Row invariance: a row's bits independent of batch composition and position (basalt contract).

---

## C8. MoE dispatch

- [ ] **C8.1** Router top-k: exact reduction order, tie by lowest index, epsilon clamp; parity test.
- [ ] **C8.2** Group by distinct expert so each expert's rows are computed once per layer.
- [ ] **C8.3** Hit/miss split with exact destination indexing for CPU/GPU cooperative compute.
- [ ] **C8.4** Tier decisions: VRAM / peer / pinned RAM / file; miss distribution and bus-gap scheduling.
- [ ] **C8.5** CPU pool: epoch-CAS flat batch, per-core workers, cgroup quota, SIMD ISA probe, VNNI where available.
- [ ] **C8.6** Doorbell ring/PDL on sm_90+ only; mapped host word for peer kernels.
- [ ] **C8.7** Adaptive tier: decayed routing counts, fixed-size rounds, deterministic window-based cadence.
- [ ] **C8.8** EPLB / expert shuffling with symmetric memory where supported.
- [ ] **C8.9** MoE union math documented: distinct experts touched at R rows ≈ `E(1−(1−k/E)^R)`.

---

## C9. Speculative decoding

- [ ] **C9.1** Drafter registered and pack contains draft weights; draft KV isolated from target.
- [ ] **C9.2** Window length from calibrated chances/cost model; per-request adaptation.
- [ ] **C9.3** Greedy identity: drafted output equals plain decode bitwise; logit rows identical.
- [ ] **C9.4** Rejection sampling: accept `min(1, p/q)` with residual redistribution; seeded per position.
- [ ] **C9.5** Confidence prediction error tracked (`batch_confidence_error`).
- [ ] **C9.6** Prompt-lookup/suffix drafter: open-addressed tables, longest/most-recent match rule.
- [ ] **C9.7** Confidence-scheduled budget: global `total_q` solved from measured throughput curve.
- [ ] **C9.8** Grammar/logit bias applied to every verified row; first rejected row ends the window.
- [ ] **C9.9** `dl` (tokens per window) and `acc` reported per request.

---

## C10. Sampling, tokenizer, grammar

- [ ] **C10.1** Chain order: penalties → top_k → top_p → min_p → temperature → pick; bias adds, penalties scale.
- [ ] **C10.2** Counter-based RNG keyed by `(seed, absolute position)`; separate namespaces for pick/draft/keep.
- [ ] **C10.3** Deterministic Gumbel argmax path matches torch.argmax tie/NaN rule.
- [ ] **C10.4** Batch-invariant test: same prompt in batch 64 vs singly identical (DeepInfer).
- [ ] **C10.5** Top-k/top-p via radix histogram, no full sort; stable tie handling.
- [ ] **C10.6** Per-row penalty histories inside verify windows.
- [ ] **C10.7** BPE: open-addressed merge table, piece memo, ignore_merges, pretokenizer regex parity.
- [ ] **C10.8** Grammar guard redraws first refused token under mask; no allowed token → clean error.

---

## C11. CUDA graphs, PDL, launch overhead

- [ ] **C11.1** Capture per topology/composition; graph cache keyed by row count/segment table.
- [ ] **C11.2** Per-step values are *data* in device buffers, never kernel arguments (QSA step-buffer rule).
- [ ] **C11.3** Graph waits poll events; no memory-only spin; `cudaGraphUpload` before first replay.
- [ ] **C11.4** PDL **only on sm_90+**: `griddepcontrol.wait`/`launch_dependents`, weight staging before wait
  (basalt `pdl.hpp`). On sm_50, reverse this: graphs + low kernel count.
- [ ] **C11.5** Padding decode batches to uniform shape to stay in FULL graphs.
- [ ] **C11.6** Fusion passes: RMS+MUL+ROPE, MULMUL+GLU, norm+rope+Hadamard+cast+KV-store.
- [ ] **C11.7** Custom-op dispatch bypass in eager (`eager_bypass_custom_op`) if using torch.
- [ ] **C11.8** Empty-cache/freeze-GC around capture; shared graph memory pool; graph memory labeled.

---

## C12. Build and kernel organization

- [ ] **C12.1** One `.cu` per instantiation axis (head size, dtype, block size), one dispatch unit
  (vLLM `csrc/AGENTS.md`); kernels in include-only headers.
- [ ] **C12.2** No per-unit `#define` changing a shared function body (ODR violation → silently wrong kernels).
- [ ] **C12.3** Every declared dispatch arm has a definition; cold-build critical path measured with ccache off.
- [ ] **C12.4** Per-model layering enforced: shared code never names a model; models never include each other.
- [ ] **C12.5** Per-arch default tables measured and reversible; lossy defaults warned and reverted if measured worse.
- [ ] **C12.6** No system Python/bare pip in repos that require `uv`; toolchain versions pinned.

---

## C13. Performance measurement checklist

- [ ] **C13.1** Nsight Systems: one decode step = one graph or many kernels? gaps? H2D/D2H on critical path?
- [ ] **C13.2** NCU on GEMV: instructions per weight, constant-cache sectors (**any traffic in IQ4_NL dot = bug**),
  shared-memory wavefronts, DRAM throughput %, achieved occupancy, stall reasons.
- [ ] **C13.3** NCU on GEMM: tensor-core utilization, shared-memory bank conflicts, occupancy, tail effects.
- [ ] **C13.4** Roofline: `expected_ms = active_weight_bytes / effective_BW`; compare to measured, label the gap.
- [ ] **C13.5** Decode sweep: batch 1/2/4/8/16/32 and ctx 1/32/64/128; report tok/s and TTFT separately.
- [ ] **C13.6** Prefill sweep: pp105/512/1024+; report tokens/s and time-to-first-token.
- [ ] **C13.7** ARBD/ABBA alternation against the reference build; median + spread, no cherry-picking.
- [ ] **C13.8** Probe your own hardware: H2D/HBM/RAM/CPU-expert rates; seed plans from measurements.
- [ ] **C13.9** Log `acc`, `dl`, tier hit rates, PCIe share, prompt-cache hit per request.

---

## C14. Quality and identity gates

- [ ] **C14.1** Kernel parity: same math, different launch shapes → bitwise equal (or documented float-rounding tolerance).
- [ ] **C14.2** Batch check: 1–3 rows, order/reverse/pairs, bitwise equals solo.
- [ ] **C14.3** Spec identity: `--spec 0` vs `--spec N`, greedy, bitwise; full logit rows identical.
- [ ] **C14.4** CLI identity across commits on fixed fixtures.
- [ ] **C14.5** Quant gate: paired KLD/top-1 with 95% CI vs BF16, on named hardware.
- [ ] **C14.6** Perplexity/AIME/GPQA regression where model-affecting changes occur.
- [ ] **C14.7** Lossy flags: warned at start, refused by community benchmarks, TV distance quantified.
- [ ] **C14.8** No measurement reported that was not produced; static findings tagged as such.

---

## C15. Serve / API / product surface

- [ ] **C15.1** OpenAI chat/completions, Anthropic messages, Responses, MCP, streaming SSE, logprobs, logit_bias.
- [ ] **C15.2** Keep-alive pings on long prompt reads; reasoning and tool calls streamed in model-specific format.
- [ ] **C15.3** Cancellation propagates to engine (`STOP`/`BSTOP`); disconnect handled.
- [ ] **C15.4** Session affinity by headers, longest-prefix slot choice, LRU fallback.
- [ ] **C15.5** Status/metrics/slots endpoints with live tier map and per-slot acceptance stats.
- [ ] **C15.6** Memory guards: VRAM/RAM/page-cache floors; OOM pacer; conversation spill.
- [ ] **C15.7** Sleep/unload/wake and VRAM elastic resize; queued resize semantics under load.

---

## C16. Final sign-off

- [ ] **C16.1** Every perf number has hardware, build, config, repetitions and date attached.
- [ ] **C16.2** Every failure above either fixed or documented with suspected cause and owner.
- [ ] **C16.3** The change that fixes decode does not regress prefill (re-run C13.5 + C13.6).
- [ ] **C16.4** All identity gates pass after the final change (C14.1–C14.4).
- [ ] **C16.5** Findings shared in a form another person can reproduce from these checkboxes alone.

---

## C17. CPU decode (IQ4_NL) — spec-only recommendations

*Reference: llama.cpp x86 `ggml_vec_dot_iq4_nl_q8_0` (`arch/x86/quants.c:4002-4084`) and the scalar fallback
(`quants.c:1302-1329`). No kernel source is written here — these are requirements for your vecopt CPU path.*

- [ ] **C17.1** Codebook in a **register**, not memory: load the 16 int8 values once with `_mm_loadu_si128` and lookup
  via `_mm_shuffle_epi8(values128, nibble_mask)` (AVX2 path, `quants.c:4021-4035`). The GPU equivalent of your
  `__byte_perm` fix. *Fail:* `kvalues_iq4nl[x.qs[j] & 0xf]` scalar indexing (the generic path, `quants.c:1322-1325`).
- [ ] **C17.2** Nibble extraction: mask low/high nibbles with `0x0f` and `_mm_srli_epi16(...,4)`; assemble 256-bit
  vectors with `MM256_SET_M128I` (two 128-bit shuffles per block pair).
- [ ] **C17.3** Integer dot: `mul_add_epi8` (`vpmaddubsw`) + `_mm256_madd_epi16` with all-ones (`vpmaddwd`), then
  `_mm256_cvtepi32_ps` and two `__m256` FMA accumulators with the per-block `d_w × d_x` scale
  (`quants.c:4036-4046`). Unroll **two 32-value blocks per iteration**.
- [ ] **C17.4** Hoist fp16→fp32 conversion of the block scales out of the inner nibble loop; convert two scales per
  iteration, not 32 values.
- [ ] **C17.5** Activation = Q8_0 (32-element blocks, matching `QK4_NL == QK8_0`), quantized once per layer, not per
  row. Same contract as your GPU fix.
- [ ] **C17.6** SIMD dispatch: AVX2 / AVX / AVX-VNNI / AVX-512-VNNI paths selected at load by CPUID, with a scalar
  fallback only as a correctness oracle. If your CPU path currently compiles the generic loop, that is the gap.
- [ ] **C17.7** Threading: persistent pool, one output row per thread, atomic chunk claiming
  (`ggml-cpu.c:3447-3461, 1508`); **separate thread counts for decode vs prefill** (`n_threads` vs `n_threads_batch`,
  `llama-context.cpp:3099`) — over-threading a 1-row decode adds sync cost.
- [ ] **C17.8** Continuous batching on CPU: process ≥2 rows per weight-block load so the 18-byte IQ4_NL blocks are
  reused across rows; this is the CPU analogue of the GPU batch threshold (C3.9). Factor of R fewer weight reads.
- [ ] **C17.9** Memory hierarchy: hugepages/NUMA-local allocation, `madvise` sequential prefetch, weight blocks laid
  out so a row's blocks are contiguous; mmap zero-copy where supported.
- [ ] **C17.10** Roofline sanity: llama.cpp CPU ~8.4 t/s on a 358 MiB model ≈ **3 GB/s** — far below DDR bandwidth,
  so CPU decode is **instruction-limited**, not bandwidth-limited. The lever is the pshufb/vpmadd path, not more
  threads or more RAM bandwidth.
- [ ] **C17.11** Parity: per-block comparison against `ggml_vec_dot_iq4_nl_q8_0_generic` on random blocks before timing;
  SIMD and scalar must agree within the documented rounding tolerance.
- [ ] **C17.12** Preserve the winning CPU prefill path — do not change the GEMM while fixing the 1-row vec_dot.
  Re-run C13.5/C13.6 after the change.

---

### Quick index for the current case (IQ4_NL decode on sm_50)

GPU decode (already solved: ~30 -> 78 t/s): **C0.1–C0.6 → C3.1 → C3.2 → C3.3 → C3.4 → C3.6 → C3.10 → C13.1 → C13.2 → C14.1 → C16.3**. If C3.1 fails, that single item explains the gap.

CPU decode next: **C17.1 → C17.2 → C17.3 → C17.5 → C17.6 → C17.7 → C17.8 → C17.10 → C17.11 → C17.12**. The first three are the pshufb register-LUT + vpmadd path; if your CPU vecopt uses scalar `kvalues_iq4nl[code]`, that is the gap.
