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

- Weights resident as f16: 880.8 MB across 28 layers + 311.2 MB output head =
  **1.192 GB read per token**.
- Measured effective weight rate: ~42.6 GB/s over the full step; individual
  kernels reach 48.9 GB/s (gate/up) and 52.7 GB/s (head).
- At 80 GB/s theoretical peak the same path would give ~14.9 ms → 67 tok/s;
  realistically 35–37 tok/s is the ceiling for f16 streaming on this card.
- llama.cpp CUDA reaches 63 tok/s with the original 4.5-bit IQ4_NL weights
  (~0.36 GB/token). NVE's low-bit experiments were slower on Maxwell because
  there is no DP4A/integer dot product; see `cxx/cuda/README.md`.
- Attention is no longer a decode bottleneck (~2 ms at ctx 128 after the
  four-warp split); host work is ~0.2 ms; small kernels ~1.6 ms.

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
