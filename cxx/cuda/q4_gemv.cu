// Source of the sm_50 cubin embedded in novium-virt-gpu/src/cuda.rs
// (Q4_GEMV_CUBIN). Rebuild with:
//   nvcc -O3 -arch=sm_50 -cubin -o q4_gemv.cubin q4_gemv.cu
// Weights are 32-value blocks: f16 scale, 2 bytes padding, 16 bytes of signed
// 4-bit values (two per byte, low nibble first, -7..7).
#include <cstdint>
#include <cuda_fp16.h>

extern "C" __global__ void matvec_q4_f32(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int k) {
  unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  unsigned int blocks = k >> 5;
  const unsigned char* row_w = w + (size_t)row * blocks * 20;
  float acc = 0.0f;
  for (unsigned int b = 0; b < blocks; ++b) {
    const unsigned char* blk = row_w + b * 20;
    float scale = __half2float(*reinterpret_cast<const __half*>(blk));
    const unsigned int* words = reinterpret_cast<const unsigned int*>(blk + 4);
    for (unsigned int wi = 0; wi < 4; ++wi) {
      unsigned int word = words[wi];
      for (unsigned int ni = 0; ni < 8; ++ni) {
        int n = (int)((word >> (ni * 4)) & 15u);
        if (n & 8) n |= -8;
        acc = fmaf((float)n * scale, x[(b << 5) + (wi << 3) + ni], acc);
      }
    }
  }
  y[row] = acc;
}
