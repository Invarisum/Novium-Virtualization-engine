# CPU throughput / latency benchmark (Qwen3-0.6B)

Release build on Intel i5-8500 (6 cores, AVX2/FMA/F16C). Reproduce with:

```powershell
nve bench --model Qwen3-0.6B-IQ4_NL.gguf --prefill-tokens 128 --decode-tokens 16 --runs 2 --compare
```

## Current results

128-token prompt, 16 generated tokens, 2 runs (median):

| Quant | prefill | decode |
|---|---:|---:|
| BF16 | 1124 ms (**113.9 tok/s**) | 8.4 tok/s |
| Q5_K_S | 1112 ms (**115.1 tok/s**) | 8.4 tok/s |
| IQ4_NL | 1150 ms (**110.1 tok/s**) | 8.4 tok/s |
| UD-Q4_K_XL | 1082 ms (**118.3 tok/s**) | 8.2 tok/s |

With a short (8-token) prompt decode reaches ~10–13 tok/s; the 128-token
context adds attention work and drops it to ~8.4 tok/s.

Reference targets (llama.cpp-class, high-end hardware) quote realistic prefill
130–330 tok/s for quantized 0.6B models. On this 6-core i5 we reach
**110–118 tok/s** — close to the lower end, roughly 85% of it. Hitting the
middle of that band would need a wider machine or a more advanced GEMM
(AVX-512 / better tiling); this is the practical ceiling here.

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
(cosine 0.9987–0.99999, argmax `12095` `" Paris"`), and the full 32-check
feature audit passes.
