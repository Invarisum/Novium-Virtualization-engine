"""Adaptive CUDA kernels for the Python NVE mini engine.

Default: generate PTX for the *current* GPU with nvcc, strip the fixed
`.target`, and load it via CuPy (driver JIT for whatever device is present).
Fallback: CuPy RawModule(code=...) lets NVRTC compile the same CUDA source.
No fatbin, no hard-coded sm target, no driver-specific entry points.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cupy as cp

SOURCE = r"""
#include <cuda_fp16.h>
extern "C" {

__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w,
                     float* __restrict__ y, int n, float eps) {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss = fmaf(x[i], x[i], ss);
  float inv = rsqrtf(ss / (float)n + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

__global__ void k_rope(float* __restrict__ x, int head_dim, int pos,
                       int heads, float theta) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int half = head_dim >> 1;
  if (idx >= heads * half) return;
  int h = idx / half;
  int pair = idx % half;
  float* b = x + (size_t)h * head_dim;
  int i = pair;
  float a = (float)pos * powf(theta, -(float)(2 * i) / (float)head_dim);
  float c = cosf(a), s = sinf(a);
  float v0 = b[i], v1 = b[i + half];
  b[i] = fmaf(v0, c, -v1 * s);
  b[i + half] = fmaf(v0, s, v1 * c);
}

/* Primary kernel: scalar f32 CUDA-core matvec over f16 weights. */
__global__ void k_matvec(const __half* __restrict__ w, const float* __restrict__ x,
                         float* __restrict__ y, int rows, int k) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const __half* wr = w + (size_t)r * k;
  float acc = 0.0f;
  for (int i = 0; i < k; ++i) acc = fmaf(__half2float(wr[i]), x[i], acc);
  y[r] = acc;
}

__global__ void k_silu_mul(const float* __restrict__ g, const float* __restrict__ u,
                           float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float z = g[i];
    y[i] = (z / (1.0f + expf(-z))) * u[i];
  }
}

__global__ void k_add(const float* __restrict__ a, const float* __restrict__ b,
                      float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a[i] + b[i];
}

__global__ void k_argmax(const float* __restrict__ x, int* __restrict__ idx,
                         float* __restrict__ val, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float best = x[i];
  int bi = i;
  for (int j = i + blockDim.x; j < n; j += blockDim.x) {
    if (x[j] >= best) { best = x[j]; bi = j; }
  }
  idx[i] = bi;
  val[i] = best;
  __syncthreads();
  if (i == 0) {
    float b = val[0]; int k = idx[0];
    for (int p = 1; p < blockDim.x && p < n; ++p) {
      if (val[p] >= b) { b = val[p]; k = idx[p]; }
    }
    val[0] = b; idx[0] = k;
  }
}

} // extern "C"
"""


class Kernels:
    def __init__(self):
        self.mode = None
        self.mod = None
        use_ptx = os.environ.get("NVE_USE_PTX", "0") == "1"
        if use_ptx:
            try:
                self._load_ptx()
                self.mode = "runtime-ptx"
            except Exception as e:  # pragma: no cover - depends on nvcc
                print(f"[nve] runtime PTX unavailable ({e}); using NVRTC")
        if self.mod is None:
            self.mod = cp.RawModule(code=SOURCE)
            self.mode = "nvrtc"
        self.k_rms = self.mod.get_function("k_rms")
        self.k_rope = self.mod.get_function("k_rope")
        self.k_matvec = self.mod.get_function("k_matvec")
        self.k_silu_mul = self.mod.get_function("k_silu_mul")
        self.k_add = self.mod.get_function("k_add")
        self.k_argmax = self.mod.get_function("k_argmax")

    def _load_ptx(self):
        cc = cp.cuda.runtime.getDeviceProperties(0)["computeCapability"]
        arch = cc[0] * 10 + cc[1]
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "nve.cu"
            ptx = Path(d) / "nve.ptx"
            src.write_text(SOURCE)
            r = subprocess.run(
                [shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc", "-ptx", f"-arch=sm_{arch}", "-O3", "-o", str(ptx), str(src)],
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"nvcc failed: {r.stderr[-500:]}")
            text = ptx.read_text()
            # Remove the fixed target so the driver JITs for the current GPU.
            lines = [ln for ln in text.splitlines() if not ln.strip().startswith(".target")]
            ptx.write_text("\n".join(lines))
            self.mod = cp.RawModule(path=str(ptx))

    @staticmethod
    def _grid(n: int, block: int = 256) -> tuple:
        return ((n + block - 1) // block, 1, 1), (block, 1, 1)

    def rms(self, x, w, y, eps):
        self.k_rms((1, 1, 1), (1, 1, 1), (x, w, y, x.size, eps))

    def rope(self, x, pos, heads, head_dim, theta):
        total = heads * (head_dim // 2)
        g, b = self._grid(total)
        self.k_rope(g, b, (x, head_dim, pos, heads, theta))

    def matvec(self, w, x, y, rows, k):
        g, b = self._grid(rows, 128)
        self.k_matvec(g, b, (w, x, y, rows, k))

    def silu_mul(self, gate, up, y):
        g, b = self._grid(gate.size)
        self.k_silu_mul(g, b, (gate, up, y, gate.size))

    def add(self, a, b, y):
        g, blk = self._grid(a.size)
        self.k_add(g, blk, (a, b, y, a.size))

    def argmax(self, logits):
        out = cp.zeros(1, dtype=cp.int32)
        vals = cp.zeros(1, dtype=cp.float32)
        g, blk = self._grid(logits.size)
        self.k_argmax(g, blk, (logits, out, vals, logits.size))
        return int(out[0].get())
