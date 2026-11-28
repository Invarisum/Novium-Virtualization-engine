# Kaggle GPU T4 ×2 — v1.2 tensor-core / int32-core testbed

## Access

Kaggle free tier (verified Sep 2026): one GPU machine — **GPU T4 ×2** (two
NVIDIA T4, 16 GB each, ~320 GB/s per card, sm_75/Turing). P100 was retired
15 Sep 2026. Quota ~30 GPU-hours/week, 9 h per session, phone verification
required; busy times can queue you.

**Web UI:** Notebook → right sidebar **Settings / Session options** →
**Accelerator → GPU T4 ×2** → **Internet → On**.

**CLI / API:**
```bash
pip install -q kaggle
# token from kaggle.com/account → API → Create New Token → ~/.kaggle/kaggle.json (chmod 600)
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
```
`kaggle/kernel-metadata.json` pins it via `"machine_shape": "NvidiaTeslaT4"`.
No SSH on Kaggle — use notebook cells or `kaggle kernels output`. Stop the
session when idle.

## Workload models (v1.2)

| Role | Model | GPUs | Approx Q4 weight size | Fit |
|---|---|---|---:|---|
| Decode / prefill A-B | `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (16B total, 2.4B active, MoE + MLA) | 1× T4 16 GB | ~10 GB | fits with ~6 GB KV/scratch headroom |
| Tensor parallel, dense | `Qwen3.8-27B-UD-Q4_K_M` (27B dense) | 2× T4 16 GB | ~17 GB+ | row-split → ~8.5 GB+/card |
| Tensor parallel, MoE | `Qwen3.6-35B-A3B-UD-Q4_K_M` (35B total, 3B active) | 2× T4 16 GB | ~20 GB+ | row-split → ~10 GB+/card |

`UD` = Unsloth Dynamic: sensitive tensors are promoted above Q4_K_M, so actual
files are larger than a nominal Q4 estimate. All three were uploaded as **one
Kaggle Model** (one version), so the notebook shows a single attachment:

```
molordavaa/models/Gguf/default/1     # versionId 1070951, 45.7 GiB total, READY
  DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf   9.65 GiB
  Qwen3.6-35B-A3B-UD-Q4_K_M.gguf               20.62 GiB
  Qwen3.8-27B-UD-Q4_K_M.gguf                   15.43 GiB
```

`kaggle/kernel-metadata.json` carries `model_sources` for this handle; the
notebook finds the files with a recursive `/kaggle/input/**/*.gguf` glob.
API setup: `~/.kaggle/access_token` (chmod 600); current quota is 30 GPU-h/week.

**Engine gaps exposed by these models** (hard blockers today):
- `GpuInferenceEngine::new` rejects `expert_count != 0` — **2 of 3 models are
  MoE** (DeepSeek-V2-Lite and Qwen3.6-35B-A3B), so GPU decode needs expert
  routing + batched expert GEMV/DP4A.
- It also rejects `kv_lora_rank != 0` — **DeepSeek-V2 uses MLA** (compressed
  latent KV), so the KV cache and attention kernels need an MLA path.
- Neither 27B nor 35B fits one T4; tensor parallelism must shard weights by
  output rows and reduce results (no NVLink on T4 — check P2P first; if off,
  stage all-reduce through the host).

Keep the current sm_50 `vecopt` kernels as the baseline/fallback, selected by
compute capability or `NVE_GPU_BACKEND=vecopt`, with a new
`NVE_GPU_BACKEND=tensor` path for sm_75.

## What T4 changes

| Aspect | GTX 960M (v1.1 baseline) | T4 (v1.2 target) |
|---|---|---|
| Compute cap | sm_50 | sm_75 |
| Tensor cores | none | WMMA / cuBLAS FP16 GEMM |
| INT8→INT32 dot | none (no DP4A) | DP4A `__dp4a` |
| cuBLAS FP16 GEMM | NOT_SUPPORTED (err 15) | supported |
| Bandwidth | ~80 GB/s | ~320 GB/s |
| GPUs | 1 | 2 |

The fatbin already contains sm_75 cubins (`cxx/cuda/Makefile` `ARCHES`).
Tensor cores need M ≥ 16, so they accelerate **prefill**, not decode (M=1);
decode's T4 win comes from DP4A + bandwidth. Qwen3 27B prefill is the main
tensor-core target.

## Harness

`kaggle/benchmark.ipynb` checks topology, builds the fatbin + CLI, then runs:
1. baseline vecopt on one T4 (DeepSeek-Coder-V2-Lite-Instruct),
2. tensor/DP4A path on one T4 (same model),
3. tensor-parallel Qwen3.8-27B and Qwen3.6-35B-A3B on both cards.

Greedy parity is gated before any timing is accepted.

## Measured session (2026-11-28, notebook `notebookad97835440`)

- Accelerator `GPU T4 x2` is selectable in the notebook editor's Session options.
  Two Tesla T4 (`sm_75`, 15360 MiB each), **PHB** topology between GPU0/GPU1
  (same PCIe host bridge, **no NVLink/P2P**) — any tensor-parallel all-reduce
  must stage through host memory.
- The GitHub remote is private, so `git clone` inside Kaggle fails
  (`could not read Username`). Source is supplied as a private Kaggle Dataset
  (`molordavaa/nve-v12-src`, created from a zip of the tracked source files);
  Kaggle auto-extracts it to
  `/kaggle/input/datasets/molordavaa/nve-v12-src/`. Changing an input requires
  restarting the session for the mount to refresh.
- `nve bench` now accepts `--gpu-inference`, `--gpus` and `--context-tokens`;
  GPU KV capacity is set by `NVE_GPU_KV_TOKENS` (default 1024).
- Confirmed engine blockers on the real GGUFs: `GpuInferenceEngine::new`
  rejects DeepSeek (`expert_count=64`, `kv_lora_rank=512`) and the two Qwen MoE
  models; `--gpus 2` is still a no-op in `generate`. `nve bench --gpu-inference`
  with `--gpus > 1` now fails explicitly instead of silently using GPU 0.
- DeepSeek GGUF facts: 27 layers, dim 2048, 16 heads / 16 KV heads, 64 experts
  (6 active, 2 shared), expert FFN 1408, `attn_kv_a_mqa.weight` [2048,576],
  `attn_kv_b.weight` [512,4096], `attn_q.weight` [2048,3072],
  `ffn_gate_exps/up_exps/down_exps`, `ffn_gate_inp` router, YaRN factor 40.
  These names are not in the model registry's resolved role map, so MoE/MLA
  support needs explicit DeepSeek-V2 tensor-name handling in addition to the
  device kernels.
- The two Qwen files are **not dense Qwen3**: `Qwen3.8-27B` is `qwen35` and
  `Qwen3.6-35B-A3B` is `qwen35moe`, both hybrid SSM/attention graphs with
  `ssm_a/ssm_conv1d/ssm_out/attn_qkv/attn_gate` tensors (the MoE file also has
  `ffn_*_exps` + `ffn_gate_inp_shexp`). NVE has no SSM path at all, so these
  models cannot exercise NVE tensor parallelism until that graph is added —
  adding `--gpus`/row sharding alone is insufficient.
- Baseline on the live session: NVE DeepSeek exits with
  `GPU inference does not support MoE models`; NVE Qwen3.8-27B exits with
  `missing GGUF tensor blk.0.ffn_norm.weight` (uses `post_attention_norm`).
  The T4s report `PHB` (no P2P), so host-staged collectives are required.
- llama.cpp reference (`b12774` prebuilt, DeepSeek Q4_K_M, Kaggle CPU, 6
  threads): `pp128 = 18.3 ± 0.1 tok/s`, `tg32 = 6.47 ± 0.00 tok/s`.
  The CUDA build did **not** load its CUDA backend on Kaggle (only RPC + CPU
  backends were registered: `libggml-cuda.so` wants `libcudart.so.12` /
  `libcublas.so.12`, which are not on the image; supplying the cudart 12.8
  runtime package still did not register the CUDA device). A 32k prefill run
  made no progress after ~25 min and was stopped. Treat the numbers above as
  CPU-only reference, not a T4 comparison.


## v2 implementation status (2026-11-28)

Implemented and pushed (`2a52ab5`):
- `novium-virt-gpu/src/v2.rs` + `cxx/cuda/v2_kernels.cu`: Q4_K and Q8_0
  device dequant, absorbed-MLA fused attention, depthwise SSM conv, gated
  delta net, RoPE-at-offset, norms/gates.
- `novium-virt-llm/src/engine/gpu_v2.rs`: DeepSeek-V2 MLA + top-k MoE with
  resident quantized experts, Qwen3.5 hybrid GDN/full-attention graph,
  Qwen3.5-MoE FFN, and 2-GPU model parallelism (layer split + host-staged
  hidden transfer; T4 pair is PHB, no P2P).
- `--gpu-v2` on `nve generate`, `--gpus 2`, `NVE_GPU_KV_TOKENS`.
- `make -C cxx/cuda` now also builds `kernels.cubin` (sm_75).

Validation **not completed**. On the Kaggle image, the embedded sm_50 PTX
kernels are rejected by the CUDA 13 JIT, and module loading from both the
fatbin and a fresh sm_75 cubin returns CUDA error 700 (`ILLEGAL_ADDRESS`)
from Rust, while an equivalent Python ctypes call loads the same cubin
successfully. DeepSeek weights load without OOM after keeping Q8_0 experts
resident, but the first v2 kernel launch cannot be made to work. 32k context
also needs a chunked prefill path (the current v2 loop is token-by-token).

`cargo check` and 216 local tests pass; the v2 path is compile-validated only.


## Colab attempt (2026-11-29)

Notebook `1lmDIPMpsvY_bADLC9nCd8CA-ULxKMjsL`, T4 runtime, no quota limit.
Harness `scripts/colab_run.py`: clones the public repo, generates sm_75 PTX
with `nvcc -ptx` and points `NVE_PTX_FILE` at it, builds the CLI without the
fatbin feature, downloads DeepSeek Q4_K_M from HF, then runs `--gpu-v2`.

Findings:
- Runtime PTX override works in principle: the sm_75 PTX file loads fine via
  Python ctypes (`cuModuleLoadData` -> 0), and the harness reaches full model
  load on one T4 (`v2 device=Tesla T4 layers=27`).
- The remaining blocker is driver-level error 700 from Rust's dynamic symbol
  calls (`cuModuleLoadData` / `cuMemcpyHtoD_v2` / `cuMemAlloc_v2`) after the
  first few operations. Isolated probes show: standalone libloading calls
  work; calling `cudaSetDevice` after `cuCtxCreate_v2` makes them fail with
  700; the engine no longer calls it. The failure moves between allocation,
  module load and memcpy as fixes are applied, but does not disappear.
- 32k prefill still needs a chunked path (v2 prefill is token-by-token).
