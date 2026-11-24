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
// Fused argmax over the output head: one CTA, warp shfl_xor on (value,index)
// pairs then a shared reduction. Uses >= so the LAST tied max wins, matching
// Rust's Iterator::max_by used by the host path (bit-exact greedy parity).
extern "C" __global__ void argmax_f32(
    const float* __restrict__ x, unsigned int n,
    unsigned int* __restrict__ out_idx, float* __restrict__ out_val) {
  __shared__ float sv[8];
  __shared__ unsigned int si[8];
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  float bv = -INFINITY;
  unsigned bi = 0;
  for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = x[i];
    if (v >= bv) { bv = v; bi = i; }
  }
  for (int off = 16; off; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffff, bv, off);
    const unsigned oi = __shfl_xor_sync(0xffffffff, bi, off);
    if (ov >= bv || (ov == bv && oi > bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? sv[lane] : -INFINITY;
    unsigned i = (lane < 8) ? si[lane] : 0u;
    for (int off = 4; off; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffff, v, off);
      const unsigned oi = __shfl_xor_sync(0xffffffff, i, off);
      if (ov >= v || (ov == v && oi > i)) { v = ov; i = oi; }
    }
    if (lane == 0) { *out_idx = i; *out_val = v; }
  }
}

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
  for (unsigned int k = lane * 8u; k < K; k += 256u) {
    const uint2 cc = *reinterpret_cast<const uint2*>(rc + k);
    const float d = __half2float(*reinterpret_cast<const __half*>(rs + (k >> 4) * 2u));
    const float4 x0 = *reinterpret_cast<const float4*>(x + k);
    const float4 x1 = *reinterpret_cast<const float4*>(x + k + 4u);
    float bs = fmaf((float)(int8_t)(cc.x       ), x0.x, 0.0f);
    bs = fmaf((float)(int8_t)(cc.x >>  8), x0.y, bs);
    bs = fmaf((float)(int8_t)(cc.x >> 16), x0.z, bs);
    bs = fmaf((float)(int8_t)(cc.x >> 24), x0.w, bs);
    bs = fmaf((float)(int8_t)(cc.y       ), x1.x, bs);
    bs = fmaf((float)(int8_t)(cc.y >>  8), x1.y, bs);
    bs = fmaf((float)(int8_t)(cc.y >> 16), x1.z, bs);
    bs = fmaf((float)(int8_t)(cc.y >> 24), x1.w, bs);
    acc = fmaf(bs, d, acc);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[row] = acc;
}

// Fused Q/K/V GEMV: three projections in one launch. One warp per output row
// across the concatenated Q/K/V row space; input is the already-normalised
// activation buffer. Removes two GEMV launches per layer.
extern "C" __global__ void vecopt_iq4nl_qkv_f32(
    const unsigned char* __restrict__ Wq,
    const unsigned char* __restrict__ Wk,
    const unsigned char* __restrict__ Wv,
    const float* __restrict__ x,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    unsigned int nq, unsigned int nk, unsigned int nv,
    unsigned int K) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp;
  const unsigned int total = nq + nk + nv;
  if (row >= total) return;
  const unsigned char* W; unsigned int rows, local; float* out;
  if (row < nq) { W = Wq; rows = nq; local = row; out = q; }
  else if (row < nq + nk) { W = Wk; rows = nk; local = row - nq; out = k; }
  else { W = Wv; rows = nv; local = row - nq - nk; out = v; }
  const unsigned int blocks = K >> 5;
  const unsigned int co = ((rows * blocks * 2u) + 3u) & ~3u;
  const unsigned char* rs = W + local * blocks * 2u;
  const unsigned char* rc = W + co + (size_t)local * K;
  float acc = 0.f;
  for (unsigned int kk = lane * 8u; kk < K; kk += 256u) {
    const uint2 cc = *reinterpret_cast<const uint2*>(rc + kk);
    const float d = __half2float(*reinterpret_cast<const __half*>(rs + (kk >> 5) * 2u));
    const float4 x0 = *reinterpret_cast<const float4*>(x + kk);
    const float4 x1 = *reinterpret_cast<const float4*>(x + kk + 4u);
    float bs = fmaf((float)(int8_t)(cc.x       ), x0.x, 0.f);
    bs = fmaf((float)(int8_t)(cc.x >>  8), x0.y, bs);
    bs = fmaf((float)(int8_t)(cc.x >> 16), x0.z, bs);
    bs = fmaf((float)(int8_t)(cc.x >> 24), x0.w, bs);
    bs = fmaf((float)(int8_t)(cc.y       ), x1.x, bs);
    bs = fmaf((float)(int8_t)(cc.y >>  8), x1.y, bs);
    bs = fmaf((float)(int8_t)(cc.y >> 16), x1.z, bs);
    bs = fmaf((float)(int8_t)(cc.y >> 24), x1.w, bs);
    acc = fmaf(bs, d, acc);
  }
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) out[local] = acc;
}

// Fused gate + up GEMV with SwiGLU epilogue (doc 10B.6 #5): one warp per
// output row reads both planar IQ4_NL matrices in lockstep, accumulates two
// dot products, and writes silu(gate)*up directly. Removes two GEMV launches
// plus the silu_mul launch and both activation round trips.
extern "C" __global__ void vecopt_iq4nl_gateup_f32(
    const unsigned char* __restrict__ Wg,
    const unsigned char* __restrict__ Wu,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int K) {
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= rows) return;
  const unsigned int blocks = K >> 5;
  const unsigned int code_off = ((rows * blocks * 2u) + 3u) & ~3u;
  const unsigned char* rg = Wg + row * blocks * 2u;
  const unsigned char* ru = Wu + row * blocks * 2u;
  const unsigned char* cg = Wg + code_off + (size_t)row * K;
  const unsigned char* cu = Wu + code_off + (size_t)row * K;
  float ag = 0.0f, au = 0.0f;
  for (unsigned int k = lane * 8u; k < K; k += 256u) {
    const uint2 wg = *reinterpret_cast<const uint2*>(cg + k);
    const uint2 wu = *reinterpret_cast<const uint2*>(cu + k);
    const float dg = __half2float(*reinterpret_cast<const __half*>(rg + (k >> 5) * 2u));
    const float du = __half2float(*reinterpret_cast<const __half*>(ru + (k >> 5) * 2u));
    const float4 x0 = *reinterpret_cast<const float4*>(x + k);
    const float4 x1 = *reinterpret_cast<const float4*>(x + k + 4u);
    float bg = fmaf((float)(int8_t)(wg.x       ), x0.x, 0.0f);
    bg = fmaf((float)(int8_t)(wg.x >>  8), x0.y, bg);
    bg = fmaf((float)(int8_t)(wg.x >> 16), x0.z, bg);
    bg = fmaf((float)(int8_t)(wg.x >> 24), x0.w, bg);
    bg = fmaf((float)(int8_t)(wg.y       ), x1.x, bg);
    bg = fmaf((float)(int8_t)(wg.y >>  8), x1.y, bg);
    bg = fmaf((float)(int8_t)(wg.y >> 16), x1.z, bg);
    bg = fmaf((float)(int8_t)(wg.y >> 24), x1.w, bg);
    float bu = fmaf((float)(int8_t)(wu.x       ), x0.x, 0.0f);
    bu = fmaf((float)(int8_t)(wu.x >>  8), x0.y, bu);
    bu = fmaf((float)(int8_t)(wu.x >> 16), x0.z, bu);
    bu = fmaf((float)(int8_t)(wu.x >> 24), x0.w, bu);
    bu = fmaf((float)(int8_t)(wu.y       ), x1.x, bu);
    bu = fmaf((float)(int8_t)(wu.y >>  8), x1.y, bu);
    bu = fmaf((float)(int8_t)(wu.y >> 16), x1.z, bu);
    bu = fmaf((float)(int8_t)(wu.y >> 24), x1.w, bu);
    ag = fmaf(bg, dg, ag);
    au = fmaf(bu, du, au);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) {
    ag += __shfl_down_sync(0xffffffff, ag, off);
    au += __shfl_down_sync(0xffffffff, au, off);
  }
  if (lane == 0) y[row] = (ag / (1.0f + expf(-ag))) * au;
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

  for (unsigned int k = lane * 8u; k < K; k += 256u) {
    const uint2 cc = *reinterpret_cast<const uint2*>(rc + k);
    const float d = __half2float(*reinterpret_cast<const __half*>(rs + (k >> 5) * 2u));
    const float4 x0 = *reinterpret_cast<const float4*>(x + k);
    const float4 x1 = *reinterpret_cast<const float4*>(x + k + 4u);
    float bs = fmaf((float)(int8_t)(cc.x       ), x0.x, 0.0f);
    bs = fmaf((float)(int8_t)(cc.x >>  8), x0.y, bs);
    bs = fmaf((float)(int8_t)(cc.x >> 16), x0.z, bs);
    bs = fmaf((float)(int8_t)(cc.x >> 24), x0.w, bs);
    bs = fmaf((float)(int8_t)(cc.y       ), x1.x, bs);
    bs = fmaf((float)(int8_t)(cc.y >>  8), x1.y, bs);
    bs = fmaf((float)(int8_t)(cc.y >> 16), x1.z, bs);
    bs = fmaf((float)(int8_t)(cc.y >> 24), x1.w, bs);
    acc = fmaf(bs, d, acc);
  }
#pragma unroll
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[row] = acc;
}
