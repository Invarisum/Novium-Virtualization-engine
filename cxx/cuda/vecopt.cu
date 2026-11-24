#include <cuda_fp16.h>

// vecopt — original IQ4_NL x f32 GEMV for sm_50.
// Written from the requirements in REVERSE_ENGINEERING.md Part 10; no kernel
// source from any other engine is used.
//
// GGUF IQ4_NL weights are repacked ONCE at load into a planar layout:
//   [0 .. rows*(K/32)*2)                fp16 block scales
//   [pad to 4 .. + rows*K)              int8 codebook values, one per weight
// The nonlinear codebook is applied on the host at repack time, so the hot
// loop has no nibble unpack, no codebook lookup and no __constant__ traffic.
// One warp per output row; lane l walks K in contiguous 4-byte chunks so both
// the code and activation loads are coalesced across the warp. FP32
// accumulation; the block scale is applied after the dot, exactly once.
// No dp4a (unavailable on sm_50).

// vecopt_q6k_planar_f32 — Q6K-derived planar x f32 GEMV for the head.
// Q6K weights are repacked once at load into fp16 per-16 sub-block scales plus
// int8 6-bit code values (1.125 B/weight, never f16). Same coalesced shape as
// the IQ4 GEMV: one warp/row, contiguous 4-byte code loads, float4 activations,
// f32 accumulation, scale applied after the dot.
extern "C" __global__ void vecopt_q6k_planar_f32(
    const unsigned char* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int K) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= rows) return;
  const unsigned int subs = K >> 4;                       // 16 values per scale
  const unsigned int code_base = ((rows * subs * 2u) + 3u) & ~3u;
  const unsigned char* rs = W + row * subs * 2u;
  const unsigned char* rc = W + code_base + (size_t)row * K;
  float acc = 0.0f;
  for (unsigned int k = lane * 4u; k < K; k += 128u) {
    const unsigned int c = *reinterpret_cast<const unsigned int*>(rc + k);
    const float d = __half2float(*reinterpret_cast<const __half*>(rs + (k >> 4) * 2u));
    const float4 xv = *reinterpret_cast<const float4*>(x + k);
    float bs = fmaf((float)(int8_t)(c       ), xv.x, 0.0f);
    bs = fmaf((float)(int8_t)(c >>  8), xv.y, bs);
    bs = fmaf((float)(int8_t)(c >> 16), xv.z, bs);
    bs = fmaf((float)(int8_t)(c >> 24), xv.w, bs);
    acc = fmaf(bs, d, acc);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[row] = acc;
}

// Small-M GEMM over Q6K-derived planar weights (fp16 per-16 scales + int8
// codes). Same shape as gemm_iq4_smallm but 16-value scale granularity.
#define IQ4SMALL_BODY(MAXM)                                                              \
  const unsigned int col = blockIdx.x * 4u + (threadIdx.x >> 5);                 \
  if (col >= N) return;                                                         \
  const unsigned int lane = threadIdx.x & 31u;                                  \
  const unsigned int blocks = K >> 5;                                           \
  const unsigned int so = ((rows * blocks * 2u) + 3u) & ~3u;                    \
  const unsigned char* ws = W + col * blocks * 2u;                              \
  const unsigned char* wc = W + so + (size_t)col * K;                          \
  float acc[MAXM];                                                              \
  _Pragma("unroll") for (int m = 0; m < MAXM; ++m) acc[m] = 0.0f;               \
  for (unsigned int k = lane * 4u; k < K; k += 128u) {                          \
    const unsigned int c = *reinterpret_cast<const unsigned int*>(wc + k);      \
    const float d = __half2float(*reinterpret_cast<const __half*>(ws + (k >> 5) * 2u)); \
    _Pragma("unroll") for (int m = 0; m < MAXM; ++m) {                          \
      if (m < (int)M) {                                                         \
        const float4 xv = *reinterpret_cast<const float4*>(A + (size_t)m * K + k); \
        float bs = fmaf((float)(int8_t)(c       ), xv.x, 0.0f);                 \
        bs = fmaf((float)(int8_t)(c >>  8), xv.y, bs);                          \
        bs = fmaf((float)(int8_t)(c >> 16), xv.z, bs);                          \
        bs = fmaf((float)(int8_t)(c >> 24), xv.w, bs);                          \
        acc[m] = fmaf(bs, d, acc[m]);                                           \
      }                                                                         \
    }                                                                           \
  }                                                                             \
  _Pragma("unroll") for (int m = 0; m < MAXM; ++m) {                            \
    if (m >= (int)M) break;                                                     \
    float v = acc[m];                                                           \
    _Pragma("unroll") for (int off = 16; off; off >>= 1)                        \
      v += __shfl_down_sync(0xffffffff, v, off);                                 \
    if (lane == 0) C[(size_t)m * N + col] = v;                                  \
  }

extern "C" __global__ void gemm_iq4_smallm8(
    const unsigned char* __restrict__ W, const float* __restrict__ A,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K,
    unsigned int rows) { IQ4SMALL_BODY(8) }
extern "C" __global__ void gemm_iq4_smallm4(
    const unsigned char* __restrict__ W, const float* __restrict__ A,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K,
    unsigned int rows) { IQ4SMALL_BODY(4) }
extern "C" __global__ void gemm_iq4_smallm2(
    const unsigned char* __restrict__ W, const float* __restrict__ A,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K,
    unsigned int rows) { IQ4SMALL_BODY(2) }

#define Q6KSMALL_BODY(MAXM)                                                              \
  const unsigned int col = blockIdx.x * 4u + (threadIdx.x >> 5);                 \
  if (col >= N) return;                                                         \
  const unsigned int lane = threadIdx.x & 31u;                                  \
  const unsigned int blocks = K >> 4;                                     \
  const unsigned int so = ((rows * blocks * 2u) + 3u) & ~3u;                    \
  const unsigned char* ws = W + col * blocks * 2u;                              \
  const unsigned char* wc = W + so + (size_t)col * K;                          \
  float acc[MAXM];                                                              \
  _Pragma("unroll") for (int m = 0; m < MAXM; ++m) acc[m] = 0.0f;               \
  for (unsigned int k = lane * 4u; k < K; k += 128u) {                          \
    const unsigned int c = *reinterpret_cast<const unsigned int*>(wc + k);      \
    const float d = __half2float(*reinterpret_cast<const __half*>(ws + (k >> 4) * 2u)); \
    _Pragma("unroll") for (int m = 0; m < MAXM; ++m) {                          \
      if (m < (int)M) {                                                         \
        const float4 xv = *reinterpret_cast<const float4*>(A + (size_t)m * K + k); \
        float bs = fmaf((float)(int8_t)(c       ), xv.x, 0.0f);                 \
        bs = fmaf((float)(int8_t)(c >>  8), xv.y, bs);                          \
        bs = fmaf((float)(int8_t)(c >> 16), xv.z, bs);                          \
        bs = fmaf((float)(int8_t)(c >> 24), xv.w, bs);                          \
        acc[m] = fmaf(bs, d, acc[m]);                                           \
      }                                                                         \
    }                                                                           \
  }                                                                             \
  _Pragma("unroll") for (int m = 0; m < MAXM; ++m) {                            \
    if (m >= (int)M) break;                                                     \
    float v = acc[m];                                                           \
    _Pragma("unroll") for (int off = 16; off; off >>= 1)                        \
      v += __shfl_down_sync(0xffffffff, v, off);                                 \
    if (lane == 0) C[(size_t)m * N + col] = v;                                  \
  }


extern "C" __global__ void gemm_q6k_smallm8(
    const unsigned char* __restrict__ W, const float* __restrict__ A,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K,
    unsigned int rows) { Q6KSMALL_BODY(8) }
extern "C" __global__ void gemm_q6k_smallm4(
    const unsigned char* __restrict__ W, const float* __restrict__ A,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K,
    unsigned int rows) { Q6KSMALL_BODY(4) }
extern "C" __global__ void gemm_q6k_smallm2(
    const unsigned char* __restrict__ W, const float* __restrict__ A,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K,
    unsigned int rows) { Q6KSMALL_BODY(2) }

// Expand planar IQ4_NL weights to f32 for the cuBLAS prefill SGEMM path.
// Same byte budget as the f16 expansion but reads 1 code byte/weight instead
// of 2 f16 bytes; lets the engine keep a single weight set for both phases.
extern "C" __global__ void expand_iq4_f32(
    const unsigned char* __restrict__ W,
    float* __restrict__ out,
    unsigned int elements,
    unsigned int code_off) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  const float d = __half2float(*reinterpret_cast<const __half*>(W + (i >> 5) * 2u));
  const float c = (float)(int8_t)W[code_off + i];
  out[i] = d * c;
}

extern "C" __global__ void vecopt_iq4nl_f32(
    const unsigned char* __restrict__ W,   // scales plane then codes plane
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int K) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= rows) return;

  const unsigned int blocks = K >> 5;
  const unsigned int scale_off = row * blocks * 2u;
  const unsigned int code_base = ((rows * blocks * 2u) + 3u) & ~3u;
  const unsigned char* rs = W + scale_off;
  const unsigned char* rc = W + code_base + (size_t)row * K;
  float acc = 0.0f;

  for (unsigned int k = lane * 4u; k < K; k += 128u) {
    const unsigned int c = *reinterpret_cast<const unsigned int*>(rc + k);
    const float d = __half2float(*reinterpret_cast<const __half*>(rs + (k >> 5) * 2u));
    const float4 xv = *reinterpret_cast<const float4*>(x + k);
    float bs = fmaf((float)(int8_t)(c       ), xv.x, 0.0f);
    bs = fmaf((float)(int8_t)(c >>  8), xv.y, bs);
    bs = fmaf((float)(int8_t)(c >> 16), xv.z, bs);
    bs = fmaf((float)(int8_t)(c >> 24), xv.w, bs);
    acc = fmaf(bs, d, acc);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[row] = acc;
}
