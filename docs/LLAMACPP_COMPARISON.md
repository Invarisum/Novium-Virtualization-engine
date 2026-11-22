# Head-to-head vs llama.cpp (same host, same quants)

Measured 2026-11-22 on the i5-8500 host, 6 threads, back-to-back under the
same background load (qemu VM + browsers, ~25% host CPU). Both engines used the
same `Qwen3-0.6B-*.gguf` files.

- llama.cpp: official prebuilt **b12359** (`llama-b12359-bin-win-cpu-x64.zip`,
  `ggml-cpu-haswell.dll` = AVX2/F16C), via `llama-bench -t 6 -p N -n 32 -r 2/3`.
- NVE: release build of this worktree, `nve bench --prefill-tokens N --decode-tokens 32`.

## Results (Qwen3-0.6B-IQ4_NL)

| Context | llama.cpp pp | NVE prefill | llama.cpp tg | NVE decode | Decode gap |
|---:|---:|---:|---:|---:|---:|
| 8 | 179 tok/s | ~55 tok/s | **50.3 tok/s** | 13.9 tok/s | 3.6× |
| 128 | 307 tok/s | ~60 tok/s | **53.4 tok/s** | 7.2 tok/s | 7.4× |
| 256 | — | ~56 tok/s | — | 4.7 tok/s | — |

All four quants (BF16, IQ4_NL, Q5_K_S, UD-Q4_K_XL) show the same pattern;
llama.cpp decode is 42–53 tok/s vs NVE 7–14 tok/s.

## Honest conclusion

**NVE is not competitive with llama.cpp on raw CPU throughput** — roughly 3–7×
slower on decode and 3–5× on prefill. Earlier "~110 tok/s prefill / 17 tok/s
decode" figures were from a cleaner host moment and are still below llama.cpp.

### Root cause of the context-length collapse
`attention_step` gathers KV with `get_kv_f32` **per token per layer**. At 128
tokens × 28 layers that is ~3,600 HashMap lookups plus two `Vec<1024 f32>`
allocations per decode step. llama.cpp reads a flat contiguous KV buffer with
direct indexing. This is why NVE decode falls from 13.9 → 4.7 tok/s as context
grows 8 → 256 while llama.cpp stays ~50 tok/s.

### What we do match
Correctness, not speed: all four quants match llama.cpp b12359 logits
(cosine 0.9987–0.99999, argmax `12095` `" Paris"`). See `llama-ref/`.

NVE's advantages are features llama.cpp lacks: RAG KV injection, attention-guided
compaction for 2M logical context in ~3 GB, bitwise batch-invariant decode,
unified CLI/HTTP control, and warm session snapshots.
