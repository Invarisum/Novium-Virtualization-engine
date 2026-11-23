# CPU throughput / latency benchmark (Qwen3-0.6B)

Release build on Intel i5-8500 (6 cores, AVX2/FMA/F16C). Reproduce with:

```powershell
nve bench --model Qwen3-0.6B-IQ4_NL.gguf --prefill-tokens 128 --decode-tokens 16 --runs 2 --compare
```

## CPU lever A/B ledger (clean host, 64 decode tokens)

Every remaining CPU optimization was implemented behind a flag and A/B tested
rather than assumed. Timings include model load (~10 s), so differences are
conservative.

| Lever | Flag | 64-token time | Verdict |
|---|---|---:|---|
| f16 weight cache + 6 threads (default) | — | 12.3–12.7 s | **baseline** |
| Native quantized matvec (Q4_K/IQ4) | `NVE_NATIVE_QUANT=1` | 15.9 s | **slower** — per-token dequant costs more than the 2× bandwidth saving. Kept for memory-constrained hosts. |
| Cache-set row padding (stride +32 f16) | `NVE_WEIGHT_PAD=1` | 12.9 s | **no win** (~2% slower) |
| Fused norm+matvec | `--fusion` | 12.6 s | **no win** (~2% slower) |
| Attention-guided compaction | `--compact-budget` | 23.1 s / 128 tok | **free** (23.4 s uncompacted) |
| Exact i16 batch-invariant | `NVE_BATCH_INVARIANT=1` | 11.7 s / 48 tok | **win for determinism**: 2-thread and 6-thread outputs byte-identical; only ~7% slower than normal (was ~1.6× with the old 1-thread fallback) |

Also added an AVX-512 VNNI `dot_i16` path (`_mm512_dpwssd_epi32`) — compiles
but cannot be measured on this Coffee Lake host (no AVX-512).

**Conclusion:** on this CPU the f16 cache + 6 threads is genuinely near the
floor for the measured workload. The remaining flags are kept as opt-in
capabilities for other hardware, not claimed as wins here.

## Current results

128-token prompt, 16 generated tokens, 2 runs (median):

| Quant | prefill | decode |
|---|---:|---:|
| BF16 | 1124 ms (**113.9 tok/s**) | 8.4 tok/s |
| Q5_K_S | 1112 ms (**115.1 tok/s**) | 8.4 tok/s |
| IQ4_NL | 1150 ms (**110.1 tok/s**) | 8.4 tok/s |
| UD-Q4_K_XL | 1082 ms (**118.3 tok/s**) | 8.2 tok/s |

With a short (8-token) prompt decode reaches ~10–13 tok/s; the 128-token
context adds attention work and drops it to ~8.4 tok/s. The scheduler default
is 3 matvec workers (`NVE_THREADS` overrides); see the TTFT table below.
Measurements are noisy on a shared host — browsers and other processes can
move these numbers by 30%+, so treat them as relative, not absolute.

Reference targets (llama.cpp-class, high-end hardware) quote realistic prefill
130–330 tok/s for quantized 0.6B models. On this 6-core i5 we reach
**110–118 tok/s** — close to the lower end, roughly 85% of it. Hitting the
middle of that band would need a wider machine or a more advanced GEMM
(AVX-512 / better tiling); this is the practical ceiling here.

TTFT by prompt length (IQ4_NL, 3 threads, idle host):

| Prompt | TTFT | Decode |
|---:|---:|---:|
| 16 tokens | ~321 ms | ~8.8 tok/s |
| 32 tokens | ~293 ms | ~10.2 tok/s |
| 64 tokens | ~561 ms | ~9.8 tok/s |
| 128 tokens | ~1.3–2.2 s (noise-sensitive) | ~4–6.5 tok/s |

## What changed

The original path did ~0.15–0.62 tok/s decode and ~1.3 tok/s prefill. Key fixes:

1. **`embed()` no longer clones the 622 MB embedding table per token.**
2. **AVX2+FMA for all quant formats**, including an IQ4_NL dequant arm.
3. **f16 weight cache + AVX2/F16C dot** for decode matvecs.
4. **Persistent 6-worker pool** instead of spawning threads per call.
5. **Batched prefill**: `prefill()` now uses `prefill_chunk`, projecting all
   prompt tokens with one GEMM per layer (verified bit-identical to the old
   sequential path).
6. **GEMM rewrite**: output-column-major loop (reuses A in L2) plus a fused
   8-output AVX2 micro-kernel that loads each A row once for eight dots.
   Microbenchmark: 15 → 142 GMAC/s (~9.5x).

Output remains correct: all four GGUFs match llama.cpp b12359 logits
(cosine 0.9987–0.99999, argmax `12095` `" Paris"`), and the full 36-check
feature audit passes.

## Memory-bandwidth analysis (decode)

**Correction:** the earlier "head 25 GB/s vs layers 7 GB/s" figures were
measurement artifacts from a host loaded with a VM, browsers and a game. On a
clean host (9% background load), the `NVE_BENCH_MICRO=1` kernel microbenchmark
shows the *same* f16 matvec kernel reaching similar bandwidth at both sizes:

| Shape | Threads | Bandwidth |
|---|---:|---:|
| q (1024×2048) | 6 | ~51 GB/s |
| head (1024×151936) | 6 | ~27 GB/s |

Head and layers are within a factor of ~2, both close to this host's effective
memory ceiling. The real bottleneck is **thread count**: 6 workers gives ~1.5×
the bandwidth of 3 for both shapes. `matvec_threads()` now defaults to detected
cores capped at 6 (was fixed at 3). Clean-host decode throughput improved from
~13.7 to **~16 tok/s** (BF16, 32-token generation).

The original narrative below is retained for context but the "gap" it describes
was not reproducible:

- ~~Head projection: 311 MB in ~12 ms ⇒ ~25 GB/s — at the memory ceiling.~~
- ~~28 transformer layers: 840 MB in ~115 ms ⇒ ~7 GB/s — only ~20% of bandwidth.~~

Earlier attempts to "fix the gap" with fused Q/K/V buffers and software
prefetch were based on those loaded-host numbers and were correctly reverted
(they measured slower). The actionable finding was simply the worker count;
memory bandwidth itself is near its ceiling on this host.

### Structural experiments

- **Fused Q/K/V and gate/up weights into one contiguous f16 buffer** (one pool
  dispatch per group, one large stream per worker): measured *slower*
  (~5.6 tok/s) than separate matvecs (~8 tok/s) on this host — reverted.
- **Async prefill/decode overlap**: `nve overlap` submits a short critical
  decode request and a long prefill request to the continuous-batching engine.
  Verified the short request's first token appears at tick 2 and the long
  request's first token at tick 3 — decode and prefill interleave on the same
  tick instead of serialized. `warm_weight_cache()` pre-materializes all f16
  weights (~2.5 s one-time) so the first request avoids the conversion cost.
  This improves *end-to-end latency* under mixed load, not single-stream tok/s.
- **Async priority CPU scheduler** (`novium-virt-kernels::parallel`): 3 workers
  each own a single channel. Workers block on `recv()` (so a late-submitted job
  always wakes them), then drain all pending work and run the highest-priority
  jobs first. A two-channel design was tried first and deadlocked — workers
  slept on the wrong lane when urgent work arrived later; fixed by the single
  channel. `submit(priority, jobs)` returns a batch handle that callers can wait
  on later (true async submission); `parallel_run` blocks for the common case.
  Batch completion uses an atomic counter so the per-job cost is one atomic
  decrement, not a mutex.

  The engine now tags every kernel submission: decode paths (`decode_step`,
  `generate`, `decode_batch`, pipeline stages) use priority 1 (urgent), prefill
  paths (`prefill_chunk`, `prefill_tokens`) use priority 0 (normal). Verified by
  the `async_priority_lanes` audit check, which holds all workers with blockers,
  queues both kinds of work, then asserts urgent jobs run first. On an idle
  host performance matches the old fixed-pool scheduler; under mixed load the
  priority lanes prevent decode starvation.

## Late CPU optimizations (f16 batched decode, per-phase threads)

- **Batched decode f16 path:** `parallel_linear` now uses the f16 weight cache
  via a new `linear_batch_f16` GEMM (F16C + AVX2). Previously batched decode
  (used by the HTTP server) ran the old f32 GEMM while only single-token decode
  used f16.
- **Per-phase thread counts:** `NVE_THREADS` (default 3) controls single-token
  decode GEMV; `NVE_BATCH_THREADS` (default: detected cores, capped at 6)
  controls prefill/batched GEMM. GEMM scales with cores; GEMV is memory-bound
  and prefers fewer workers.
- **`silu_mul_into`** AVX2 kernel is now used in `decode_batch` (was inline scalar).

## Speculative decoding: measured, not faster on this host

```
nve spec-bench --model Qwen3-0.6B-BF16.gguf --draft Qwen3-0.6B-UD-Q4_K_XL.gguf \
  --prompt "The capital of France is" --decode-tokens 32 --gamma 4 --runs 3
```

Target BF16 (1200 MB), draft UD-Q4_K_XL (405 MB) — acceptance **84%**, yet
speculative was **2–3× slower** than greedy (greedy 9–11 tok/s vs spec 3–4 tok/s).
Two structural inefficiencies were found and fixed:
- the draft re-forwarded every accepted token after `propose` had already
  computed those hidden states (now cached via `propose`'s return value);
- `verify_batched` re-forwarded the accepted prefix because `decode_batch`
  didn't expose hidden states (now captured via a side channel in `DecodeItem`).

After the fixes spec improved from ~2.4 to ~3.7 tok/s but still loses to greedy:
the draft is only 3× smaller and shares the same 151936-token output head
(~311 MB f16), so drafting costs nearly as much as the target work it saves.
A genuinely tiny draft model (few layers, small vocab) is required for CPU
speculation to pay off. `--sequential` verification was also tested and was
not better.
