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
