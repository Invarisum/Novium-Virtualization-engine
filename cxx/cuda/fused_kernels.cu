/*
 * Fused inference kernels for sm_50 (Maxwell, e.g. GTX 960M).
 * Target toolkit: CUDA 12.9. Maxwell is deprecated but still supported for
 * sm_50 in CUDA 12.9; offline compilation is removed in CUDA 13.0.
 *
 * These mirror the driver-JIT PTX in novium-virt-gpu/src/cuda.rs. Build a
 * standalone cubin with `make -C cxx/cuda` or use the Rust embedded-PTX path,
 * which needs no nvcc at all.
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>

extern "C" {

/* One thread per row: out[i] = in[i] * rsqrt(mean(in^2) + eps) * w[i]. */
__global__ void rms_norm_f32(
    const float* __restrict__ in, const float* __restrict__ weight,
    float* __restrict__ out, unsigned n, unsigned weight_len,
    unsigned rows, unsigned total, float eps) {
  unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;

  const size_t off = (size_t)row * n;
  const float* x = in + off;
  float* y = out + off;

  float ss = 0.0f;
  for (unsigned i = 0; i < n; ++i) ss = fmaf(x[i], x[i], ss);
  const float inv = rsqrtf(ss / (float)n + eps);

  for (unsigned i = 0; i < n; ++i) {
    const float w = (i < weight_len) ? weight[i] : 1.0f;
    y[i] = x[i] * inv * w;
  }

  /* Trailing elements (rows*n .. total) are copied by thread 0. */
  if (row == 0) {
    for (unsigned i = rows * n; i < total; ++i) out[i] = in[i];
  }
}

/* One thread per pair: rotate (i, i+1) by pos * theta^(-i/head_dim). */
__global__ void rope_f32(
    float* __restrict__ x, unsigned head_dim, unsigned pos,
    unsigned pairs, float theta) {
  unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= pairs) return;

  const unsigned i = pair * 2;
  const float angle =
      (float)pos * powf(theta, -(float)i / (float)head_dim);
  const float c = cosf(angle);
  const float s = sinf(angle);
  const float x0 = x[i];
  const float x1 = x[i + 1];
  x[i] = fmaf(x0, c, -x1 * s);
  x[i + 1] = fmaf(x0, s, x1 * c);
}

/* One thread per element: out = silu(gate) * up. */
__global__ void silu_mul_f32(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, unsigned len) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= len) return;
  const float z = gate[i];
  out[i] = (z / (1.0f + expf(-z))) * up[i];
}

/*
 * Paged-attention decode: one thread per query head, streaming softmax over
 * logical tokens 0..=pos. Physical K/V layout is
 *   ((block * tpb + tok) * kv_dim + (h / kv_mul) * head_dim + d) f32,
 * with block = table[tok / tpb] and kv_mul = num_heads / num_kv_heads.
 */
__global__ void paged_attention_f32(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const unsigned* __restrict__ table,
    float* __restrict__ out, unsigned tpb, unsigned kv_dim,
    unsigned head_dim, unsigned num_heads, unsigned num_kv_heads,
    unsigned pos, unsigned table_len, unsigned kv_len, float scale) {
  unsigned h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= num_heads) return;

  const unsigned kv_mul = num_heads / num_kv_heads ? num_heads / num_kv_heads : 1;
  const unsigned head_off = (h / kv_mul) * head_dim;
  const float* qrow = q + (size_t)h * head_dim;
  float* acc = out + (size_t)h * head_dim;

  for (unsigned d = 0; d < head_dim; ++d) acc[d] = 0.0f;
  float m = -INFINITY;
  float l = 0.0f;

  for (unsigned b = 0; b < table_len; ++b) {
    const unsigned t_start = b * tpb;
    if (t_start > pos) break;

    const unsigned phys = table[b];
    for (unsigned tok = 0; tok < tpb; ++tok) {
      const unsigned t = t_start + tok;
      if (t > pos) break;

      const unsigned base = phys * tpb * kv_dim + tok * kv_dim + head_off;
      if (base + head_dim > kv_len) continue;

      float score = 0.0f;
      for (unsigned d = 0; d < head_dim; ++d) {
        score = fmaf(qrow[d], k[base + d], score);
      }
      score *= scale;
      if (!isfinite(score)) continue;

      const float m_new = fmaxf(m, score);
      const float alpha = expf(m - m_new);
      const float p = expf(score - m_new);
      if (alpha != 1.0f && l > 0.0f) {
        for (unsigned d = 0; d < head_dim; ++d) acc[d] *= alpha;
      }
      for (unsigned d = 0; d < head_dim; ++d) {
        acc[d] = fmaf(p, v[base + d], acc[d]);
      }
      l = fmaf(l, alpha, p);
      m = m_new;
    }
  }

  if (l > 0.0f) {
    for (unsigned d = 0; d < head_dim; ++d) acc[d] /= l;
  }
}

}  // extern "C"

// v2 kernels (Q4_K dequant, MLA, GDN, conv) share this fatbin.
#include "v2_kernels.cu"
