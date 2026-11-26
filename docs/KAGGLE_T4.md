# Kaggle GPU T4 ×2 — v1.2 tensor-core / int32-core testbed

## Access

Kaggle free tier (verified Sep 2026): one GPU machine — **GPU T4 ×2** (two
NVIDIA T4, 16 GB each, ~320 GB/s per card, sm_75/Turing). P100 was retired on
15 Sep 2026 and existing P100 notebooks were migrated to T4 ×2. Quota is
~30 GPU-hours/week, 9 h per session, phone verification required. Busy times
can queue you.

**Web UI**
1. New Notebook → right sidebar **Settings / Session options**.
2. **Accelerator → GPU T4 ×2** (not P100 — that is a single card).
3. **Internet → On** (needed to clone this repo / fetch weights).
4. Start session; it restarts into a CUDA container.

**CLI / API** (unattended runs):
```bash
pip install -q kaggle
# put the token from kaggle.com/account → API → Create New Token
# at ~/.kaggle/kaggle.json (chmod 600)
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
```
`kaggle/kernel-metadata.json` pins it declaratively via
`"machine_shape": "NvidiaTeslaT4"`, `"enable_gpu": true`.
No SSH on Kaggle — use notebook cells (`!cmd`) or push a kernel and read
`kaggle kernels output`. Stop the session when idle to save quota.

## What T4 changes for the engine

| Aspect | GTX 960M (v1.1 baseline) | T4 (v1.2 target) |
|---|---|---|
| Compute cap | sm_50 | sm_75 |
| Tensor cores | none | WMMA / cuBLAS FP16 GEMM |
| INT8→INT32 dot | none (no DP4A) | DP4A `__dp4a` |
| cuBLAS FP16 GEMM | NOT_SUPPORTED (err 15) | supported |
| Bandwidth | ~80 GB/s | ~320 GB/s |
| GPUs | 1 | 2 |

The existing fatbin already contains native sm_75 cubins (`cxx/cuda/Makefile`
`ARCHES`), so module loading works today. What is missing is the tensor-core /
DP4A kernels and 2-GPU orchestration. Keep the sm_50 `vecopt` kernels as the
fallback/baseline and select at runtime by compute capability (or a
`NVE_GPU_BACKEND=vecopt|tensor` override).

**Important expectations:**
- Tensor cores need M ≥ 16, so they accelerate **prefill** (batch GEMM), not
  decode (M=1). Decode on T4 should use DP4A + the higher bandwidth.
- T4 has **no NVLink**; PCIe peer-to-peer is often disabled. Before building
  tensor parallelism, run `cudaDeviceCanAccessPeer` in the notebook. If P2P is
  off, use layer/pipeline split or row-split with host-staged all-reduce over
  PCIe, and measure whether it beats one card.

## Harness

`kaggle/benchmark.ipynb` + `kaggle/kernel-metadata.json` clone the repo, build
the CUDA fatbin with sm_75, verify both GPUs, then benchmark:
1. baseline vecopt path (`NVE_GPU_BACKEND=vecopt`) per GPU,
2. tensor path (`NVE_GPU_BACKEND=tensor`) per GPU,
3. 2-GPU tensor-parallel path.

Upload the 358 MiB `Qwen3-0.6B-IQ4_NL.gguf` as a Kaggle Dataset (or download it
in the notebook) — it is not in git.

Benchmark commands:
```bash
CUDA_VISIBLE_DEVICES=0 nve bench --model Qwen3-0.6B-IQ4_NL.gguf \
  --prefill-tokens 128 --decode-tokens 32 --runs 5 --gpu-inference
CUDA_VISIBLE_DEVICES=1 ...            # second card
nve bench ... --gpu-inference --gpus 2   # tensor parallel (v1.2)
```
