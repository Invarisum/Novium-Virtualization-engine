/*
 * v2 kernels: Q4_K dequant, latent-attention (MLA), gated delta net (GDN),
 * depthwise causal conv, and small elementwise ops. Compiled into the same
 * multi-arch fatbin as fused_kernels.cu. No external CUDA libraries needed.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

extern "C" {

/* ---- f16 GEMV: one thread per output row. ---- */
__global__ void v2_matvec_f16_f32(
    const __half* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int rows, int k) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const __half* wr = w + (size_t)r * k;
  float acc = 0.0f;
  for (int i = 0; i < k; ++i) acc = fmaf(__half2float(wr[i]), x[i], acc);
  y[r] = acc;
}

__global__ void v2_add_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a[i] + b[i];
}

__global__ void v2_argmax_f32(
    const float* __restrict__ x, int* __restrict__ idx,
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
  // one extra pass across the partial winners in this block
  if (i == 0) {
    float b = val[0]; int k = idx[0];
    int stride = blockDim.x;
    // partials live in val[0..min(n,blockDim.x)); reduce serially (small count)
    for (int p = 1; p < stride && p < n; ++p) {
      if (val[p] >= b) { b = val[p]; k = idx[p]; }
    }
    val[0] = b; idx[0] = k;
  }
}

/* ---- Q4_K: 256 weights / 144 bytes. One thread per block. ---- */
__global__ void v2_dequant_q4k_f16(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, int blocks) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) return;
  const uint8_t* p = src + (size_t)b * 144;
  float d   = __half2float(*(const __half*)(p));
  float dmin = __half2float(*(const __half*)(p + 2));
  const uint8_t* sc = p + 4;
  const uint8_t* q  = p + 16;
  float smin[8];
  float sd[8];
  for (int j = 0; j < 8; ++j) {
    int s1 = sc[j] & 15, m1 = sc[j] >> 4;
    sd[j] = d * (float)(s1 - 8);
    smin[j] = dmin * (float)m1;
  }
  __half* out = dst + (size_t)b * 256;
  int di = 0;
  for (int j = 0; j < 4; ++j) {
    int s1 = sd[j * 2], m1 = smin[j * 2];
    int s2 = sd[j * 2 + 1], m2 = smin[j * 2 + 1];
    const uint8_t* qb = q + j * 32;
    for (int l = 0; l < 32; ++l) {
      out[di++] = __float2half_rn(s1 * (float)(qb[l] & 15) - m1);
    }
    for (int l = 0; l < 32; ++l) {
      out[di++] = __float2half_rn(s2 * (float)(qb[l] >> 4) - m2);
    }
  }
}

/* ---- Q8_0: 32 weights / 34 bytes: f16 d + 32 int8 values. ---- */
__global__ void v2_dequant_q8_0_f16(
    const uint8_t* __restrict__ src, __half* __restrict__ dst, int blocks) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= blocks) return;
  const uint8_t* p = src + (size_t)b * 34;
  float d = __half2float(*(const __half*)p);
  __half* out = dst + (size_t)b * 32;
  for (int i = 0; i < 32; ++i) {
    out[i] = __float2half_rn(d * (float)(int8_t)p[2 + i]);
  }
}

/* ---- RoPE on the tail `rope` dims of each `stride`-sized head (NeoX). ---- */
__global__ void v2_rope_tail_f32(
    float* __restrict__ x, int stride, int rope, int heads, int pos, float theta,
    int rows) {
  int row = blockIdx.y;
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= heads || row >= rows) return;
  int pair = threadIdx.y;
  int half = rope >> 1;
  if (pair >= half) return;
  float* base = x + (size_t)row * stride * heads + (size_t)h * stride + (stride - rope);
  int i = pair << 1;
  float a = (float)pos * powf(theta, -(float)i / (float)rope);
  float c = cosf(a), s = sinf(a);
  float v0 = base[i], v1 = base[i + half];
  base[i] = fmaf(v0, c, -v1 * s);
  base[i + half] = fmaf(v0, s, v1 * c);
}

/* RoPE at an explicit offset inside each head (Qwen3.5 MRoPE text path). */
__global__ void v2_rope_head_f32(
    float* __restrict__ x, int off, int stride, int rope, int heads,
    int pos, float theta, int rows) {
  int row = blockIdx.y;
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= heads || row >= rows) return;
  int pair = threadIdx.y;
  int half = rope >> 1;
  if (pair >= half) return;
  float* base = x + (size_t)row * stride * heads + (size_t)h * stride + off;
  int i = pair << 1;
  float a = (float)pos * powf(theta, -(float)i / (float)rope);
  float c = cosf(a), s = sinf(a);
  float v0 = base[i], v1 = base[i + half];
  base[i] = fmaf(v0, c, -v1 * s);
  base[i + half] = fmaf(v0, s, v1 * c);
}

/* ---- MLA attention: fused score/softmax/weighted latent sum. ----
 * q_abs  [rows, heads, qlora]      absorbed non-rotary query
 * q_rope [rows, heads, rope]
 * lat    [tokens, kv_heads, qlora + rope]   compressed KV cache
 * out    [rows, heads, qlora]      weighted latent per head (absorb V later)
 */
__global__ void v2_mla_attn_f32(
    const float* __restrict__ q_abs, const float* __restrict__ q_rope,
    const float* __restrict__ lat, float* __restrict__ out,
    float* __restrict__ sq, float* __restrict__ sr,
    float* __restrict__ spart, float* __restrict__ sacc,
    int heads, int kv_heads, int qlora, int rope, int pos0, int rows, float scale) {
  int h = blockIdx.x;
  int row = blockIdx.y;
  if (h >= heads || row >= rows) return;
  int tid = threadIdx.x;
  int nt = blockDim.x;
  int group = heads / kv_heads;
  int kh = h / group;
  int key_dim = qlora + rope;
  const float* qa = q_abs + ((size_t)row * heads + h) * qlora;
  const float* qr = q_rope + ((size_t)row * heads + h) * rope;
  float* o = out + ((size_t)row * heads + h) * qlora;

  // Scratch is [heads, rows, qlora], [heads, rows, rope], [heads, rows, nt],
  // [heads, rows, qlora] device buffers supplied by the caller.
  size_t cell = (size_t)blockIdx.y * heads + h;
  sq  += cell * qlora;
  sr  += cell * rope;
  spart += cell * nt;
  sacc += cell * qlora;
  for (int i = tid; i < qlora; i += nt) sq[i] = qa[i];
  for (int i = tid; i < rope; i += nt) sr[i] = qr[i];
  __syncthreads();

  float maxs = -1e30f, sum = 0.0f;
  for (int i = tid; i < qlora; i += nt) sacc[i] = 0.0f;
  int lim = pos0 + row + 1;
  for (int t = 0; t < lim; ++t) {
    const float* c = lat + ((size_t)t * kv_heads + kh) * key_dim;
    float part = 0.0f;
    for (int i = tid; i < qlora; i += nt) part = fmaf(c[i], sq[i], part);
    for (int i = tid; i < rope; i += nt) part = fmaf(c[qlora + i], sr[i], part);
    spart[tid] = part;
    __syncthreads();
    // block reduce max
    if (tid == 0) {
      float m = spart[0];
      for (int i = 1; i < nt; ++i) if (spart[i] > m) m = spart[i];
      float ms = m * scale;
      if (ms > maxs) {
        float corr = __expf(maxs - ms);
        sum = sum * corr;
        for (int i = 0; i < qlora; ++i) sacc[i] *= corr;
        maxs = ms;
      }
      float p = __expf(ms - maxs);
      sum += p;
      for (int i = 0; i < qlora; ++i) sacc[i] = fmaf(p, c[i], sacc[i]);
    }
    __syncthreads();
  }
  float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
  for (int i = tid; i < qlora; i += nt) o[i] = sacc[i] * inv;
}

/* ---- depthwise causal conv over [history(d_conv-1)+new tokens, channels] ---- */
__global__ void v2_ssm_conv_f32(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int channels, int d_conv, int rows) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const float* wc = w + (size_t)c * d_conv;
  for (int t = 0; t < rows; ++t) {
    float acc = 0.0f;
    for (int k = 0; k < d_conv; ++k) {
      acc = fmaf(x[(size_t)(t + k) * channels + c], wc[k], acc);
    }
    y[(size_t)t * channels + c] = acc;
  }
}

/* ---- gated delta net, one block per value head ----
 * state layout [S,S] row-major: row j is column j of the state matrix.
 */
__global__ void v2_gdn_f32(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ b, float* __restrict__ s,
    float* __restrict__ out, float* __restrict__ s_out,
    int S, int Hk, int Hv, int kda, int rows) {
  int hv = blockIdx.x;
  if (hv >= Hv) return;
  int hk = hv % Hk;
  int tid = threadIdx.x;
  float* st = s + (size_t)hv * S * S;
  float scale = 1.0f / sqrtf((float)S);
  const float* qh = q + (size_t)hk * S;
  const float* kh = k + (size_t)hk * S;
  const float* vh = v + (size_t)hv * S;
  for (int t = 0; t < rows; ++t) {
    const float* qt = qh + (size_t)t * Hk * S;
    const float* kt = kh + (size_t)t * Hk * S;
    const float* vt = vh + (size_t)t * Hv * S;
    const float* gt = g + ((size_t)t * Hv + hv) * (kda ? S : 1);
    float beta = b[(size_t)t * Hv + hv];
    for (int j = tid; j < S; j += blockDim.x) {
      float decay = kda ? expf(gt[j]) : expf(gt[0]);
      float* row = st + (size_t)j * S;
      float dotk = 0.0f;
      for (int i = 0; i < S; ++i) {
        row[i] *= decay;
        dotk = fmaf(row[i], kt[i], dotk);
      }
      float delta = (vt[j] - dotk) * beta;
      float o = 0.0f;
      for (int i = 0; i < S; ++i) {
        row[i] = fmaf(delta, kt[i], row[i]);
        o = fmaf(row[i], qt[i], o);
      }
      out[((size_t)t * Hv + hv) * S + j] = o * scale;
    }
    __syncthreads();
  }
  for (int i = tid; i < S * S; i += blockDim.x) s_out[(size_t)hv * S * S + i] = st[i];
}

__global__ void v2_sigmoid_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

__global__ void v2_l2norm_f32(
    const float* __restrict__ x, float* __restrict__ y, int head_dim, int heads, float eps) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= heads) return;
  const float* v = x + (size_t)h * head_dim;
  float ss = 0.0f;
  for (int i = 0; i < head_dim; ++i) ss = fmaf(v[i], v[i], ss);
  float inv = rsqrtf(ss / (float)head_dim + eps);
  for (int i = 0; i < head_dim; ++i) y[(size_t)h * head_dim + i] = v[i] * inv;
}

__global__ void v2_mul_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a[i] * b[i];
}

__global__ void v2_silu_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float z = x[i];
    y[i] = z / (1.0f + expf(-z));
  }
}

__global__ void v2_softplus_f32(const float* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = log1pf(expf(x[i]));
}

/* Per-head RMSNorm with a shared weight vector of length `dim`. */
__global__ void v2_rms_norm_heads(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int dim, int heads, float eps) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= heads) return;
  const float* v = x + (size_t)h * dim;
  float* o = y + (size_t)h * dim;
  float ss = 0.0f;
  for (int i = 0; i < dim; ++i) ss = fmaf(v[i], v[i], ss);
  float inv = rsqrtf(ss / (float)dim + eps);
  for (int i = 0; i < dim; ++i) o[i] = v[i] * inv * w[i];
}

/* Per-head RMSNorm multiplied by silu(gate) — qwen35 GDN output gate. */
__global__ void v2_norm_gated_heads(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ gate, float* __restrict__ y,
    int dim, int heads, float eps) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= heads) return;
  const float* v = x + (size_t)h * dim;
  const float* g = gate + (size_t)h * dim;
  float* o = y + (size_t)h * dim;
  float ss = 0.0f;
  for (int i = 0; i < dim; ++i) ss = fmaf(v[i], v[i], ss);
  float inv = rsqrtf(ss / (float)dim + eps);
  for (int i = 0; i < dim; ++i) {
    float z = g[i];
    o[i] = v[i] * inv * w[i] * (z / (1.0f + expf(-z)));
  }
}

} // extern "C"
