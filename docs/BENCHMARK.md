# Benchmarks and validation (v1.1)

Hardware used for all numbers below unless stated otherwise:

| Component | Value |
|---|---|
| GPU | NVIDIA GTX 960M, GM107, sm_50, 2 GB, max 1.2 GHz, ~17 W sustained |
| CPU | Intel i5-4210M, 2 cores / 4 threads, AVX2/FMA/F16C, single-channel DDR3 |
| Driver / toolkit | 580.178.04, CUDA 12.0 PTX JIT-ed by driver |
| Model | Qwen3-0.6B-IQ4_NL.gguf (358 MiB, 596 M params) |
| Method | ≥5 repetitions, median reported, host load recorded; `nvidia-smi` clocks noted for GPU |

Reproduce:

```bash
sudo modprobe nvidia-uvm                       # required after host restart
nve speed-check                                # CPU, 5 runs, 128-prefill / 32-decode
nve bench --model Qwen3-0.6B-IQ4_NL.gguf \
  --prefill-tokens 128 --decode-tokens 32 --runs 5
NVE_PROFILE=1 nve bench --model Qwen3-0.6B-IQ4_NL.gguf --prefill-tokens 16 --decode-tokens 8 --runs 1
NVE_BENCH_MICRO=1 nve bench --model Qwen3-0.6B-IQ4_NL.gguf --prefill-tokens 16 --decode-tokens 8 --runs 1 --gpu-inference
```

## GPU (full-device `--gpu-inference`)

| Test | NVE v1.1 | llama.cpp CUDA `e412c6f` | Ratio |
|---|---:|---:|---:|
| Prefill pp105 | ~521 t/s | 406.5 ± 0.7 t/s | 1.28× |
| Decode, ctx 1 / 32 | 81.6 / 80.3 t/s | — | — |
| Decode, ctx 64 / 105 / 128 | 79.2 / 77.6 / 76.9 t/s | tg32 63.3 ± 2.4, tg128 64.2 ± 0.1 | ~1.2–1.27× |
| End-to-end, 64 tokens | **80.3 t/s** | — | — |
| Decode with `--gpu-spec` (repetitive) | ~90 t/s | — | — |

Reference: llama.cpp CPU on the same box = 31.7 t/s (4 threads), so the GPU path is ~2.5× faster than CPU llama.cpp.

### GPU kernel evolution (measured, same hardware)

| Stage | decode | What changed |
|---|---:|---|
| f16 warp GEMV baseline | 36.7 t/s | f16 resident weights, per-token launches |
| vecopt IQ4_NL planar | 55 t/s | original register-only nibble→int8 codebook repack; no `__constant__` lookup |
| + Q6K planar head | 64 t/s | head kept quantized (fp16 per-16 scales + int8 codes) instead of f16 |
| + fused QKV / gate-up, 8-wide ILP, 8-warp attention | 77–81 t/s | fewer launches, more instruction-level parallelism |
| + device argmax | **80 t/s** | 8 B D2H instead of 608 KB, no host 152k-element scan |

### Choices rejected by measurement

- **CUDA graphs**: unsupported on the default stream here (`cuStreamBeginCapture` error 900) and GPU-bound anyway (eager cuLaunchKernel ~26 µs of real GEMV work vs ~2 µs CPU launch cost).
- **4-bit nibble packing**: at DRAM scale it reached 32 GB/s vs 61 GB/s for the planar int8 layout — Maxwell instruction cost dominates the saved bytes.
- **512-thread / warp-only RMSNorm**: both slower than the existing 256-thread coalesced kernel.
- **16-warp attention**: no gain at ctx 128.

Full detail: [GPU_HARDWARE_LIMITS.md](GPU_HARDWARE_LIMITS.md).

## CPU (`generate` / `speed-check`)

| Metric | v1.1 | llama.cpp CPU `e412c6f` | Ratio / status |
|---|---:|---:|---|
| Prefill pp128 | 194–355 t/s (load-dependent) | 113 t/s | beats reference |
| Decode, 32 tokens (idle host) | ~13 t/s | ~31.7 t/s | 41% — **target not met** |
| Decode, 32 tokens (loaded host, loadavg 4–7) | ~5–8 t/s | — | host-bound |

The CPU path is correct (token-for-token parity with llama.cpp greedy on the tested prompts) but slower on decode. `docs/SPEED_ROADMAP.md` records the honest 47%-of-llama.cpp result on the original i5-8500 test box and why ≥95% was not reached.

### CPU dot A/B harness

An isolated harness linked llama.cpp's exported `ggml_vec_dot_iq4_nl_q8_0` from `libggml-cpu.so` and compared it to our dot on identical synthetic data, pinned to core 0:

| Kernel | ns/row (1024 values) |
|---|---:|
| llama.cpp AVX2 `pshufb`+`maddubs` | 98–100 |
| NVE current i16 `madd` | 202 |
| Independent `maddubs` rewrite (register LUT, two accumulators) | 140 |

The rewrite gave a ~7% end-to-end gain but flipped near-tie greedy tokens on 2 of 3 test prompts, so it was **not shipped**; parity is a hard gate. The remaining 140 → 98 ns is the focused next step — it needs exact Q8_0 activation packing (f32 code scale, fp16 applied scale, per 32-value block) and matching reduction order.

## Correctness

- GPU logits match the sequential GPU path at lengths 8/32/105/128 with non-identity RoPE positions (max diff 1.5e-5 → 6.8e-5).
- CPU greedy output matches llama.cpp b12359 on tested prompts; full 36-check feature audit passes (`nve feature-check`).
- `cargo test --workspace` green; renaming commit `5b2a0e4` changed no behavior (re-run parity after rename).

## Symbol renaming (v1.1)

`RENAMES.md` dictionary applied to the engine (Tier 1+2): `iq4_nl_*` → `dot_nonlinear4_*`, `q6k_fused*` → `super6_fused*`, `q8_0_*` → `byte8_*`, `get_scale_min_k4` → `unpack_super_scale_min`, `KVALUES_*` → `CODEBOOK_*` / `GRID_*`. `vecopt` symbols, GPU cubin string symbols, GGUF metadata keys and enum variants are unchanged (external contracts). No upstream identifier remains in internal engine code.
