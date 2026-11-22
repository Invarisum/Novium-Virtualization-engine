#include <cuda_fp16.h>

// IQ4_NL codebook (gguf KVALUES_IQ4NL).
__device__ __constant__ signed char KQ[16] = {
  -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

// Variant 2: repacked IQ4_NL, 20-byte aligned blocks (f16 scale + 2 pad +
// 16 nibble bytes). Warp per output row, lane owns disjoint 32-weight blocks.
extern "C" __global__ void gemv_iq4_repack(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned rows, unsigned k) {
  unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned row = blockIdx.x * 4 + warp;
  if (row >= rows) return;
  unsigned blocks = k >> 5;
  const unsigned char* rw = w + (size_t)row * blocks * 20;
  float acc = 0.f;
  for (unsigned b = lane; b < blocks; b += 32) {
    const unsigned char* blk = rw + b * 20;
    float scale = __half2float(*reinterpret_cast<const __half*>(blk));
    const unsigned int* words = reinterpret_cast<const unsigned int*>(blk + 4);
    const float* xb = x + (b << 5);
    for (int wi = 0; wi < 4; ++wi) {
      unsigned int word = words[wi];
      for (int ni = 0; ni < 8; ++ni) {
        int n = (int)((word >> (ni * 4)) & 15u);
        acc = fmaf((float)KQ[n] * scale, xb[(wi << 3) + ni], acc);
      }
    }
  }
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[row] = acc;
}

// Variant 3: expanded INT8 codebook values, 36-byte blocks (f16 scale +
// 2 pad + 32 signed codebook bytes). No nibble unpack in the hot loop.
extern "C" __global__ void gemv_iq4_int8(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned rows, unsigned k) {
  unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned row = blockIdx.x * 4 + warp;
  if (row >= rows) return;
  unsigned blocks = k >> 5;
  const unsigned char* rw = w + (size_t)row * blocks * 36;
  float acc = 0.f;
  for (unsigned b = lane; b < blocks; b += 32) {
    const unsigned char* blk = rw + b * 36;
    float scale = __half2float(*reinterpret_cast<const __half*>(blk));
    const signed char* code = reinterpret_cast<const signed char*>(blk + 4);
    const float* xb = x + (b << 5);
    for (int j = 0; j < 32; ++j)
      acc = fmaf((float)code[j] * scale, xb[j], acc);
  }
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[row] = acc;
}
