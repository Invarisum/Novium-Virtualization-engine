# CPU throughput / latency benchmark (Qwen3-0.6B)

Measured on the host CPU with the release build, using `nve bench`. These are
wall-clock measurements of the **current scalar CPU reference path**, not the
AVX2/GPU fast paths. Timings vary with machine load; treat them as relative,
not absolute hardware claims.

Reproduce:

```powershell
nve bench --model Qwen3-0.6B-IQ4_NL.gguf --prefill-tokens 16 --decode-tokens 8 --runs 2 --compare
```

`prefill ms` is the time to process the prompt, `ttft ms` includes the first
sampled token, `decode ms` is the time for the generated tail, and `tok/s` is
generated tokens per second during decode.

## Quant format comparison

8-token prompt, 4 generated tokens, 1 run:

| Model | load (ms) | prefill (ms) | TTFT (ms) | decode (ms) | decode tok/s |
|---|---:|---:|---:|---:|---:|
| BF16 | 6533 | 40187 | 41791 | 26946 | 0.15 |
| Q5_K_S | 3744 | 16079 | 17077 | 13086 | 0.31 |
| IQ4_NL | 3660 | 5655 | 6509 | 6449 | 0.62 |
| UD-Q4_K_XL | 4271 | 16726 | 17643 | 11829 | 0.34 |

IQ4_NL is ~4x faster than BF16 here; the dominant cost is the 151936-vocab
output projection, whose per-token work scales with the dequantized weight
bandwidth.

## Execution-mode comparison (IQ4_NL)

16-token prompt, 8 generated tokens, 2 runs, median reported:

| Config | prefill (ms) | TTFT (ms) | decode (ms) | decode tok/s |
|---|---:|---:|---:|---:|
| baseline | 11880 | 12697 | 14584 | 0.64 |
| fusion | 15915 | 16902 | 15035 | 0.54 |
| fused-qkv | 17968 | 18905 | 17820 | 0.50 |
| kv-quant | 13721 | 14930 | 15546 | 0.61 |
| tp2 | 18137 | 19239 | 20298 | 0.55 |

On this small model the fusion/fused-QKV/tensor-parallel flags do not improve
throughput — they materialize dequantized weights or spawn sharded threads,
and the extra overhead outweighs the saved matvec work. KV quantization is
roughly neutral for short prompts (its benefit grows with context length).
These flags are functional-correctness features, not CPU speedups at 0.6B.
