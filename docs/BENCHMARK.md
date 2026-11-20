# CPU throughput / latency benchmark (Qwen3-0.6B)

Release build on Intel i5-8500 (6 cores, AVX2/FMA/F16C). Reproduce with:

```powershell
nve bench --model Qwen3-0.6B-IQ4_NL.gguf --prefill-tokens 64 --decode-tokens 32 --runs 3 --compare
```

`prefill ms` processes the prompt, `ttft ms` includes the first sampled token,
`decode ms` is the generated tail, and `tok/s` is decode throughput. First run
in a process includes one-time f16 weight-cache construction.

## After CPU optimization

64-token prompt, 32 generated tokens, 3 runs on IQ4_NL:

| metric | value |
|---|---:|
| prefill | 5351 ms (**~12 tok/s**) |
| TTFT | 5366 ms |
| decode | 3454 ms / 32 tokens (**9.27 tok/s**) |

8-token prompt, 16 generated tokens, 2 runs (median), all quant formats:

| Model | prefill (ms) | TTFT (ms) | decode (ms) | decode tok/s |
|---|---:|---:|---:|---:|
| BF16 | 508 | 524 | 1371 | **12.49** |
| Q5_K_S | 458 | 473 | 1437 | **13.13** |
| IQ4_NL | 464 | 482 | 1545 | **12.66** |
| UD-Q4_K_XL | 621 | 640 | 1556 | **10.81** |

## What changed

The original path was ~0.15–0.62 tok/s. Four fixes produced the ~20–40x gain:

1. **`embed()` no longer clones the whole dequantized embedding table every
   token.** `Model::tensor_f32` returns an owned copy; calling it per token
   copied ~622 MB. The embedding rows are now materialized once in
   `InferenceEngine::embed_table`.
2. **AVX2+FMA for all quant formats.** The old whitelist limited vectorized
   dequant matvec to F32/Q8_0/Q4_0; BF16, K-quants and IQ4_NL walked weights
   scalar-wise with an integer division per element.
3. **f16 weight cache + AVX2/F16C dot.** Layer and output-head weights are
   converted once to f16 (half the memory traffic) and dotted with a 4-way
   unrolled `_mm256_cvtph_ps`/`_mm256_fmadd_ps` kernel.
4. **Persistent worker pool.** Row-sharded matvecs reuse 6 long-lived workers
   instead of spawning threads per call.

Output remains correct: all four GGUFs still match llama.cpp b12359 logits
(cosine 0.9986–0.99999, argmax `12095` `" Paris"`).

Note: the fusion/fused-QKV flags are still not CPU speedups at 0.6B — they
materialize dequantized weights and cost more than they save. Use the default
path for throughput.
