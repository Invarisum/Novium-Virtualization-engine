#include <cuda_fp16.h>

// C[M,N] = A[M,K] * B^T[N,K]. A is f32 row-major, B is f16 row-major, C is f32.
// Optimised for small M (speculative verification windows, M<=8).
//
// Each warp owns one output column (one row of B) and keeps all M dot products
// in registers, so B is read exactly once for the whole window. A is tiny and
// L2-resident. Four warps per block keep the grid size reasonable for the
// 151936-row output head.
#define SMALLM_BODY(MAXM)                                                        \
  const unsigned int col = blockIdx.x * 4u + (threadIdx.x >> 5);                 \
  if (col >= N) return;                                                         \
  const unsigned int lane = threadIdx.x & 31u;                                  \
  float acc[MAXM];                                                              \
  _Pragma("unroll") for (int m = 0; m < MAXM; ++m) acc[m] = 0.0f;               \
  const __half* brow = B + (size_t)col * K;                                     \
  for (unsigned int k0 = lane; k0 < K; k0 += 32) {                              \
    const float bv = __half2float(brow[k0]);                                    \
    _Pragma("unroll") for (int m = 0; m < MAXM; ++m) {                          \
      if (m < (int)M) acc[m] = fmaf(A[(size_t)m * K + k0], bv, acc[m]);         \
    }                                                                           \
  }                                                                             \
  _Pragma("unroll") for (int m = 0; m < MAXM; ++m) {                            \
    if (m >= (int)M) break;                                                     \
    float v = acc[m];                                                           \
    _Pragma("unroll") for (int off = 16; off; off >>= 1)                        \
      v += __shfl_down_sync(0xffffffff, v, off);                                 \
    if (lane == 0) C[(size_t)m * N + col] = v;                                  \
  }

extern "C" __global__ void gemm_f16_smallm8(
    const float* __restrict__ A, const __half* __restrict__ B,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K) {
  SMALLM_BODY(8)
}

extern "C" __global__ void gemm_f16_smallm4(
    const float* __restrict__ A, const __half* __restrict__ B,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K) {
  SMALLM_BODY(4)
}

extern "C" __global__ void gemm_f16_smallm2(
    const float* __restrict__ A, const __half* __restrict__ B,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K) {
  SMALLM_BODY(2)
}
