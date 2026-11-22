#include <cmath>

// Decode paged attention. One CTA per query head, 128 threads, each thread
// owns head_dim/128 accumulator elements in shared memory (not global).
extern "C" __global__ void paged_attention_decode_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const unsigned* __restrict__ table,
    float* __restrict__ out,
    unsigned tpb,
    unsigned kv_dim,
    unsigned head_dim,
    unsigned num_heads,
    unsigned num_kv_heads,
    unsigned pos,
    unsigned table_len,
    unsigned kv_len,
    float scale) {
  const unsigned h = blockIdx.x;
  if (h >= num_heads) return;
  const unsigned lane = threadIdx.x;

  extern __shared__ float acc[];
  for (unsigned d = lane; d < head_dim; d += 128) acc[d] = 0.f;
  __syncthreads();

  const unsigned kv_mul = num_heads / num_kv_heads;
  const unsigned head_off = (h / kv_mul) * head_dim;
  const float* qrow = q + h * head_dim;

  float m = -INFINITY;
  float l = 0.f;
  __shared__ float red[4];

  for (unsigned t = 0; t <= pos; ++t) {
    const unsigned logical = t / tpb;
    if (logical >= table_len) break;
    const unsigned phys = table[logical] * tpb + (t % tpb);
    const unsigned base = phys * kv_dim + head_off;
    if (base + head_dim > kv_len) continue;

    float s = 0.f;
    for (unsigned d = lane; d < head_dim; d += 128) {
      s = fmaf(qrow[d], k[base + d], s);
    }
    if (lane < 4) red[lane] = 0.f;
    __syncthreads();
    atomicAdd(&red[lane >> 5], s);
    __syncthreads();
    s = (red[0] + red[1] + red[2] + red[3]) * scale;
    if (!isfinite(s)) continue;

    const float m_new = fmaxf(m, s);
    const float alpha = expf(m - m_new);
    const float p = expf(s - m_new);
    for (unsigned d = lane; d < head_dim; d += 128) {
      acc[d] *= alpha;
      acc[d] = fmaf(p, v[base + d], acc[d]);
    }
    l = l * alpha + p;
    m = m_new;
  }

  for (unsigned d = lane; d < head_dim; d += 128) {
    out[h * head_dim + d] = (l > 0.f) ? acc[d] / l : 0.f;
  }
}
