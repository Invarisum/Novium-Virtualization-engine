#include <cuda_fp16.h>

// C[M,N] = A[M,K] * B^T[N,K]. A is f32, B is f16 row-major, C is f32.
// Shared tiles are transposed so inner-loop reads are contiguous.
extern "C" __global__ void gemm_f16_f32(
    const float* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    unsigned int M,
    unsigned int N,
    unsigned int K) {
  __shared__ float As[32][32];
  __shared__ __half Bs[32][32];
  const unsigned int ty = threadIdx.y;
  const unsigned int tx = threadIdx.x;
  const unsigned int row = blockIdx.y * 32 + ty;
  const unsigned int col = blockIdx.x * 32 + tx;
  float acc = 0.0f;
  for (unsigned int k0 = 0; k0 < K; k0 += 32) {
    unsigned int ki = k0 + tx;
    unsigned int ri = blockIdx.y * 32 + ty;
    unsigned int ci = blockIdx.x * 32 + ty;
    As[tx][ty] = (row < M && ki < K) ? A[(size_t)ri * K + ki] : 0.f;
    Bs[tx][ty] = (ci < N && ki < K) ? B[(size_t)ci * K + ki] : __float2half(0.f);
    __syncthreads();
    for (unsigned int i = 0; i < 32; ++i) {
      acc = fmaf(As[i][ty], __half2float(Bs[i][tx]), acc);
    }
    __syncthreads();
  }
  if (row < M && col < N) C[(size_t)row * N + col] = acc;
}
