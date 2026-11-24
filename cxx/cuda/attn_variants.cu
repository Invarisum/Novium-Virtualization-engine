#include <cmath>

// A: one warp per query head; lane owns dims lane, lane+32, lane+64, lane+96.
extern "C" __global__ void attn_warp1(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const unsigned* __restrict__ table,
    float* __restrict__ out, unsigned tpb, unsigned kv_dim, unsigned head_dim,
    unsigned num_heads, unsigned num_kv_heads, unsigned pos,
    unsigned table_len, unsigned kv_len, float scale) {
  const unsigned h = blockIdx.x;
  if (h >= num_heads) return;
  const unsigned lane = threadIdx.x;
  const unsigned kv_mul = num_heads / num_kv_heads;
  const unsigned head_off = (h / kv_mul) * head_dim;
  const float* qrow = q + h * head_dim;

  float qv[4], acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned d = lane + j * 32;
    qv[j] = (d < head_dim) ? qrow[d] : 0.f;
  }
  float m = -INFINITY, l = 0.f;

  for (unsigned t = 0; t <= pos; ++t) {
    unsigned logical = t / tpb;
    if (logical >= table_len) break;
    unsigned phys = table[logical] * tpb + (t % tpb);
    unsigned base = phys * kv_dim + head_off;
    if (base + head_dim > kv_len) continue;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned d = lane + j * 32;
      if (d < head_dim) s = fmaf(qv[j], k[base + d], s);
    }
    for (int off = 16; off; off >>= 1)
      s += __shfl_down_sync(0xffffffff, s, off);
    s = __shfl_sync(0xffffffff, s, 0) * scale;
    if (!isfinite(s)) continue;
    float mn = fmaxf(m, s), a = expf(m - mn), p = expf(s - mn);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned d = lane + j * 32;
      if (d < head_dim) acc[j] = acc[j] * a + p * v[base + d];
    }
    l = l * a + p;
    m = mn;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned d = lane + j * 32;
    if (d < head_dim) out[h * head_dim + d] = (l > 0.f) ? acc[j] / l : 0.f;
  }
}

// B: four warps per head, disjoint token slices, one final cross-warp merge.
extern "C" __global__ void attn_warp4(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const unsigned* __restrict__ table,
    float* __restrict__ out, unsigned tpb, unsigned kv_dim, unsigned head_dim,
    unsigned num_heads, unsigned num_kv_heads, unsigned pos,
    unsigned table_len, unsigned kv_len, float scale) {
  const unsigned h = blockIdx.x;
  if (h >= num_heads) return;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned lane = threadIdx.x & 31;
  const unsigned kv_mul = num_heads / num_kv_heads;
  const unsigned head_off = (h / kv_mul) * head_dim;
  const float* qrow = q + h * head_dim;

  float qv[4], acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned d = lane + j * 32;
    qv[j] = (d < head_dim) ? qrow[d] : 0.f;
  }
  float m = -INFINITY, l = 0.f;

  for (unsigned t = warp; t <= pos; t += 4) {
    unsigned logical = t / tpb;
    if (logical >= table_len) break;
    unsigned phys = table[logical] * tpb + (t % tpb);
    unsigned base = phys * kv_dim + head_off;
    if (base + head_dim > kv_len) continue;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned d = lane + j * 32;
      if (d < head_dim) s = fmaf(qv[j], k[base + d], s);
    }
    for (int off = 16; off; off >>= 1)
      s += __shfl_down_sync(0xffffffff, s, off);
    s = __shfl_sync(0xffffffff, s, 0) * scale;
    if (!isfinite(s)) continue;
    float mn = fmaxf(m, s), a = expf(m - mn), p = expf(s - mn);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned d = lane + j * 32;
      if (d < head_dim) acc[j] = acc[j] * a + p * v[base + d];
    }
    l = l * a + p;
    m = mn;
  }

  __shared__ float sacc[4][32][4];
  __shared__ float sm[4][32], sl[4][32];
#pragma unroll
  for (int j = 0; j < 4; ++j) sacc[warp][lane][j] = acc[j];
  sm[warp][lane] = m;
  sl[warp][lane] = l;
  __syncthreads();

  float M = -INFINITY;
#pragma unroll
  for (int w = 0; w < 4; ++w) M = fmaxf(M, sm[w][lane]);
  if (M == -INFINITY) M = 0.f;  // all warps empty (defensive)
  float denom = 0.f, result[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    // Empty warps have m=-INF and l=0. Skip them entirely: exp(-INF - M)
    // is fine when M is finite, but the explicit guard avoids 0*INF below.
    if (sm[w][lane] == -INFINITY || sl[w][lane] <= 0.f) continue;
    float a = expf(sm[w][lane] - M);
    denom += sl[w][lane] * a;
#pragma unroll
    for (int j = 0; j < 4; ++j) result[j] += sacc[w][lane][j] * a;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned d = lane + j * 32;
    if (d < head_dim)
      out[h * head_dim + d] = (denom > 0.f) ? result[j] / denom : 0.f;
  }
}

extern "C" __global__ void attn_warp8(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const unsigned* __restrict__ table,
    float* __restrict__ out, unsigned tpb, unsigned kv_dim, unsigned head_dim,
    unsigned num_heads, unsigned num_kv_heads, unsigned pos,
    unsigned table_len, unsigned kv_len, float scale) {
  const unsigned h = blockIdx.x;
  if (h >= num_heads) return;
  const unsigned warp = threadIdx.x >> 5;
  const unsigned lane = threadIdx.x & 31;
  const unsigned kv_mul = num_heads / num_kv_heads;
  const unsigned head_off = (h / kv_mul) * head_dim;
  const float* qrow = q + h * head_dim;

  float qv[4], acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned d = lane + j * 32;
    qv[j] = (d < head_dim) ? qrow[d] : 0.f;
  }
  float m = -INFINITY, l = 0.f;

  for (unsigned t = warp; t <= pos; t += 8) {
    unsigned logical = t / tpb;
    if (logical >= table_len) break;
    unsigned phys = table[logical] * tpb + (t % tpb);
    unsigned base = phys * kv_dim + head_off;
    if (base + head_dim > kv_len) continue;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned d = lane + j * 32;
      if (d < head_dim) s = fmaf(qv[j], k[base + d], s);
    }
    for (int off = 16; off; off >>= 1)
      s += __shfl_down_sync(0xffffffff, s, off);
    s = __shfl_sync(0xffffffff, s, 0) * scale;
    if (!isfinite(s)) continue;
    float mn = fmaxf(m, s), a = expf(m - mn), p = expf(s - mn);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned d = lane + j * 32;
      if (d < head_dim) acc[j] = acc[j] * a + p * v[base + d];
    }
    l = l * a + p;
    m = mn;
  }

  __shared__ float sacc[8][32][4];
  __shared__ float sm[8][32], sl[8][32];
#pragma unroll
  for (int j = 0; j < 4; ++j) sacc[warp][lane][j] = acc[j];
  sm[warp][lane] = m;
  sl[warp][lane] = l;
  __syncthreads();

  float M = -INFINITY;
#pragma unroll
  for (int w = 0; w < 8; ++w) M = fmaxf(M, sm[w][lane]);
  if (M == -INFINITY) M = 0.f;  // all warps empty (defensive)
  float denom = 0.f, result[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    // Empty warps have m=-INF and l=0. Skip them entirely: exp(-INF - M)
    // is fine when M is finite, but the explicit guard avoids 0*INF below.
    if (sm[w][lane] == -INFINITY || sl[w][lane] <= 0.f) continue;
    float a = expf(sm[w][lane] - M);
    denom += sl[w][lane] * a;
#pragma unroll
    for (int j = 0; j < 4; ++j) result[j] += sacc[w][lane][j] * a;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned d = lane + j * 32;
    if (d < head_dim)
      out[h * head_dim + d] = (denom > 0.f) ? result[j] / denom : 0.f;
  }
}
