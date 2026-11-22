// One CTA per row, 256 threads. Coalesced loads and a shared reduction replace
// the old one-thread-per-row PTX loop over n elements.
extern "C" __global__ void rms_norm_f32(
    const float* __restrict__ in,
    const float* __restrict__ weight,
    float* __restrict__ out,
    unsigned n,
    unsigned weight_len,
    unsigned rows,
    unsigned total,
    float eps) {
  const unsigned row = blockIdx.x;
  if (row >= rows) return;
  const unsigned tid = threadIdx.x;
  const float* x = in + (size_t)row * n;
  float* y = out + (size_t)row * n;
  float ss = 0.f;
  for (unsigned i = tid; i < n; i += 256) ss = fmaf(x[i], x[i], ss);
  __shared__ float partial[8];
  if (tid < 8) partial[tid] = 0.f;
  __syncthreads();
  atomicAdd(&partial[tid >> 5], ss);
  __syncthreads();
  float sum = partial[0] + partial[1] + partial[2] + partial[3]
            + partial[4] + partial[5] + partial[6] + partial[7];
  float inv = rsqrtf(sum / (float)n + eps);
  for (unsigned i = tid; i < n; i += 256) {
    float w = (i < weight_len) ? weight[i] : 1.f;
    y[i] = x[i] * inv * w;
  }
  // Trailing elements (rows*n .. total) copied by first block's thread 0.
  if (row == 0 && tid == 0) {
    for (unsigned i = rows * n; i < total; ++i) out[i] = in[i];
  }
}
