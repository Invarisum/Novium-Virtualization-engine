# GPU hardware limits (GTX 960M / sm_50)
Worktree: `cuda/sm50-gtx960m`. All numbers below were measured on the
validated target, not inferred from specs.

## Hardware and environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 960M, GM107, sm_50, 2 GB GDDR5 |
| Driver | 580.178.04 (reports CUDA 13.0 capability) |
| Local toolkit | CUDA 12.0 (`nvcc`/`ptxas`); PTX targets sm_50 and is JIT-ed by the driver |
| Sustained power | ~17 W laptop envelope; `nvidia-smi` reports a 200 W limit but the card thermally throttles |
| Observed clocks | 33–135 MHz when idle/throttled, up to 1202 MHz max; 71 °C during sustained load |
| CUDA init | Requires `nvidia-uvm`: `sudo modprobe nvidia-uvm` after every host restart, else `cuInit` error 999 |

Because of thermal/power throttling, absolute t/s varies 10–30% run-to-run.
Use medians from repeated runs and keep the power/clock state in the report.

## Decode: bandwidth-bound ceiling

### vecopt: original low-bit decode kernel (current path)

`cxx/cuda/vecopt.cu` is an **original** IQ4_NL GEMV written from the
requirements in `REVERSE_ENGINEERING.md` Part 10 — no kernel source from any
other engine is used. GGUF IQ4_NL weights are repacked once at load into a
planar layout (fp16 scale plane + int8 codebook-value plane, 1.0625 B/weight);
the nonlinear codebook is applied at repack time, so the hot loop has no nibble
unpack, no codebook lookup and no `__constant__` traffic. One warp per output
row, coalesced 4-byte code / float4 activation loads, f32 accumulation, block
scale applied after the dot, warp reduction via `__shfl_down_sync`. No dp4a
(unavailable on sm_50).

The tied output head (`token_embd.weight`, Q6K) is also kept quantized: it is
repacked once into a planar layout of fp16 per-16 sub-block scales + int8 6-bit
code values (1.125 B/weight, **never f16**), and read by `vecopt_q6k_planar_f32`.
Its f16 copy is retained only for prefill's multi-row/cuBLAS paths; the unused
device embed buffer was removed. Decode weight bytes are now ~0.64 GB/token.

The same planar weights serve prefill: `expand_iq4_f32` feeds cuBLAS SGEMM, and
`gemm_iq4_smallm` / `gemm_q6k_smallm` cover speculative verification windows.

| Prompt class | f16 decode | vecopt decode | speed-up |
|---|---:|---:|---:|
| natural prose | 36.7 t/s | **80.3 t/s** | **2.19x** |
| repetitive + `--gpu-spec` | 36.4 t/s | **~90 t/s** | **2.5x** |
| llama.cpp CUDA reference | — | 63.3 ± 2.4 t/s | **1.27x** |

The last increment came from `argmax_f32`: the head kernel's logits are reduced
on device to a single (index, value) pair, so decode copies 8 bytes D2H instead
of 608 KB and skips a 152k-element host argmax. The kernel uses `>=` so the
last tied max wins, matching Rust's `Iterator::max_by` (greedy parity held on
all test prompts).

Measured context sweep at 1.176 GHz (`NVE_PROFILE=1`): ctx 1/32/64/105/128 =
81.6 / 80.3 / 79.2 / 77.6 / 76.9 tok/s. The CLI end-to-end rate is ~78 tok/s
over a 64-token generation. The 80 tok/s target is met at short/medium context
and missed by ~3% at ctx 128, where attention still grows.

Further fusions applied after the 64 t/s baseline:
- `vecopt_iq4nl_qkv_f32` fuses Q/K/V into one launch (2 fewer launches/layer).
- `vecopt_iq4nl_gateup_f32` fuses gate+up+SwiGLU into one launch (2 fewer
  launches/layer, no gate/up activation round trip).
- All three body GEMVs and the head GEMV process 8 weights per lane per
  iteration (uint2 + two float4s); 16-wide regressed from register pressure.
- `attn_warp8` (8 warps/head) is dispatched for `pos > 32`; the 4-warp variant
  remains faster at short context.

**CUDA graphs were investigated and rejected.** `cuStreamBeginCapture` on the
default stream returns error 900 (unsupported) on this stack, and a capture
would require a non-default stream plus device-side `pos` for every RoPE,
attention and KV-write kernel. More importantly, nvprof shows eager launches
are GPU-bound (25.5 µs of real GEMV work per launch), so removing ~2 µs of CPU
launch time cannot move the step time. The same measurement ruled out pageable
H2D as a steady-state cost (the 4 KB embedding copy is 0.7 µs).

Parity: `cxx/cuda/vecopt_bench.cu` checks the GEMV against f16 weights
(max abs error 6.7e-4); `examples/iq4_probe.rs` checks the GEMV, expansion and
both small-M GEMMs on synthetic and **real model tensors** (IQ4_NL and Q6K
repack max error 0 vs `dequantize`); `cargo test --workspace` passes.

### Byte budget per token (f16 baseline, superseded)
- Weights resident as f16: 880.8 MB across 28 layers + 311.2 MB output head =
  **1.192 GB read per token**.
- Measured effective weight rate over a full step: ~42.6 GB/s (28.0 ms/token
  at ctx 105 → 35.7 tok/s). Individual kernels reach 48.9 GB/s (gate/up) and
  52.7 GB/s (output head).
- Reaching 40 tok/s requires 25.0 ms → **47.7 GB/s effective**, i.e. ~12%
  above current. At the advertised 80 GB/s the same path would give 14.9 ms →
  67 tok/s, but sustained clocks under the 17 W envelope are far below peak.

### Measured decode sweep (16 steps, 2 warm-up, `NVE_PROFILE=1`)
| context | ms/token | tok/s |
|---:|---:|---:|
| 1 | 29.2 | 34.3 |
| 32 | 28.5 | 35.1 |
| 64 | 33.2 | 30.2 |
| 105 | 30.0 | 33.3 |
| 128 | 33.9 | 29.5 |

The long-context drop is attention/KV growth, not host work. Serialized
category timings at ctx 105: projections ~14 ms, other small kernels ~13 ms,
attention+KV ~2 ms (four-warp shared-memory kernel), host/transfers ~0.2 ms.

### Comparison with llama.cpp CUDA (same GGUF, `-ngl 99`)
| Engine | decode t/s | weight bytes read |
|---|---:|---:|
| NVE (f16 resident, legacy) | 30–35 | 1.192 GB/token |
| NVE (vecopt, current) | 64.3 | ~0.64 GB/token (IQ4_NL + Q6K planar) |
| llama.cpp CUDA | 63.3 ± 2.4 (tg32) | ~0.36 GB/token (4.5-bit IQ4_NL) |
| llama.cpp CPU (6 threads) | 8.4 ± 0.1 (tg128) | n/a |

NVE decode is ~0.5x of llama.cpp CUDA but ~4x faster than llama.cpp CPU.

### Why earlier low-bit attempts lost (and what changed)
| GEMV format (gate/up shape 1024→3072) | latency | effective BW |
|---|---:|---:|
| f16 | 0.0335 ms | 59.5 GB/s |
| vecopt planar IQ4_NL (current) | 0.0253 ms | 42 GB/s (1.06 MB read) |
| old repacked IQ4_NL + `__constant__` codebook | 0.312 ms | 6.3 GB/s |
| old expanded INT8 codebook + f16 scale | 0.382 ms | 9.3 GB/s |

The old kernels lost because they kept the codebook in divergent `__constant__`
/global memory and unpacked nibbles in the hot loop — the exact trap documented
in Part 10B.1. vecopt removes both from the hot loop; despite a lower absolute
GB/s it reads ~1.9x fewer bytes, so it wins on time. Coalescing matters: a
lane-per-36-byte-block layout was 5x slower than the planar layout used now.

### Practical conclusion
The f16 streaming ceiling was 30–37 tok/s. With vecopt IQ4_NL plus the
Q6K-derived planar head, fused QKV/gate-up kernels and an 8-warp long-context
attention path, the unconditional rate is ~78–81 tok/s — about 1.27x llama.cpp
CUDA on the same model — and ~90 tok/s with speculative windows on repetitive
text. The remaining levers are a lower-byte weight format that keeps the
current kernel efficiency (4-bit attempts lost on Maxwell instruction cost)
and further attention tuning at long context; see `docs/ROADMAP.md`.

## Speculative GPU decode (implemented)

Enabled with `--gpu-spec` (or `NVE_GPU_SPEC=1`); `NVE_GPU_SPEC_GAMMA` sets the
draft window (default 4). A suffix n-gram table (suffixes of length 1–4, chained
into a run) proposes tokens; the target verifies the whole window in **one**
batched prefill pass, so 1 weight read produces up to γ+1 tokens. Verification
is exact greedy: a draft is accepted only if it equals the target's argmax, and
the first mismatch is replaced by the target's own argmax. The last committed
token is replayed as row 0 of the next window, so rejection costs no extra
decode step.

Two kernels were required to make this win on Maxwell:
- `cxx/cuda/gemm_smallm.cu`: one warp per output column, all M dot products in
  registers, so f16 weights are read **once** for the whole window. The cuBLAS
  path expands f16→f32 on every call and is ~33× slower at M≈3.
- The 311 MB output head uses the same GEMM (M rows, 151936 columns) instead of
  M separate 311 MB matvecs.

An acceptance-EMA gate (`ema < 0.2` → plain decode, probe every 64 steps)
prevents regressions: natural text has no sustained n-gram match and falls
back after a single probe.

| Prompt class | greedy | `--gpu-spec` | speed-up |
|---|---:|---:|---:|
| repetitive (24-token repeated phrase) | 36.4 t/s | **60.1 t/s** | **1.65×** |
| natural prose / code | 36.9 t/s | 36.9 t/s | 1.0× (no regression) |

Reproduce:

```bash
./target/release/nve generate --model Qwen3-0.6B-IQ4_NL.gguf \
  --prompt "<repetitive prompt>" --max-tokens 64 --temperature 0 \
  --gpu-inference --gpu-spec
NVE_GPU_SPEC_STATS=1 ...   # rounds/proposed/accepted/rate/tokens-per-round
```

Token-for-token identity against `--gpu-inference` without `--gpu-spec` was
verified on five prompts (natural prose, code, repetitive). `cargo test
--workspace` passes. `NVE_PREFILL_SMALLM=0` restores the cuBLAS path for
windows with M≤8.

## Prefill: compute-bound, solved for this target

- Seven projections per layer use GPU f16→f32 expansion into one reusable
  12.6 MB scratch, then cuBLAS SGEMM on the default stream (`NVE_PREFILL_GEMM=custom`
  restores the old path). RoPE and causal attention are one launch per layer.
- 105-token prefill: **~521 tok/s median** (490–723 range), versus llama.cpp
  CUDA pp105 406.5 ± 0.7 tok/s and CPU llama.cpp pp512 56 tok/s.
- cuBLAS FP16-input GEMM is unsupported on sm_50 (`CUBLAS_STATUS_NOT_SUPPORTED`,
  error 15); do not depend on it. Tensor cores, FP8/FP4 and INT8 GEMM do not
  exist on this GPU.

## Correctness and parity

- Prompt tokenization matches llama.cpp exactly for the tested prompts.
- Greedy generation matches exactly for `"The capital of France is"` and
  `"def add(a, b):"`; `"Once upon a time"` diverges at token 5 on a near-tie
  (NVE top logits 18 = 20.151, 20 = 20.094, gap 0.058). This is accumulation
  order, not a structural bug; recorded logit cosine vs llama.cpp dumps is
  0.9986–0.99999.
- Batched prefill was validated against sequential GPU prefill at lengths
  8/32/64/105/128 with non-identity RoPE positions (max logit diff 1.5e-5 to
  5.6e-5). A regression test pins the bytes-vs-elements view stride.

## Reproduce

```bash
sudo modprobe nvidia-uvm
NVE_PREFILL_TIMING=1 ./target/release/examples/gpu_debug \
  Qwen3-0.6B-IQ4_NL.gguf "<105-token prompt>"     # PREFILL_CAT ... wall=...
NVE_PROFILE=1 ./target/release/examples/profile_gpu Qwen3-0.6B-IQ4_NL.gguf
llama-bench -m Qwen3-0.6B-IQ4_NL.gguf -p 105 -n 0 -r 3 -ngl 99 -t 6
llama-bench -m Qwen3-0.6B-IQ4_NL.gguf -p 0 -n 32 -r 3 -ngl 99 -t 6
```

## Out of scope on this hardware
Tensor-core FlashAttention, FP8/INT8 GEMM/MMA, low-bit decode GEMV that beats
f16, photonic/CIM designs. See `docs/ROADMAP.md` for the full feature audit.
