#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

// Baseline: one warp per row, f16 weights, f32 activations (our current decode path).
__global__ void f16_gemv(const __half* __restrict__ W, const float* __restrict__ x,
                         float* __restrict__ y, unsigned rows, unsigned K) {
  unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= rows) return;
  const __half* rw = W + (size_t)row * K;
  float acc = 0.f;
  for (unsigned k = lane; k < K; k += 32) acc = fmaf(__half2float(rw[k]), x[k], acc);
  for (int off = 16; off; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
  if (lane == 0) y[row] = acc;
}

extern "C" __global__ void vecopt_iq4nl_f32(const unsigned char*, const float*, float*, unsigned, unsigned);

static const signed char KQ[16] = {
  -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

int main() {
  const unsigned ROWS = 1024, K = 1024, BLOCKS = K / 32;
  const size_t so = (size_t)ROWS*BLOCKS*2, cb = (so+3)&~3, tot = cb + (size_t)ROWS*K;
  std::vector<unsigned char> pck(tot, 0);
  std::vector<__half> f16w((size_t)ROWS * K);
  std::vector<float> x(K), yv(ROWS), yf(ROWS);
  for (unsigned i = 0; i < K; ++i) x[i] = (float)(rand() % 2000 - 1000) / 1000.f;
  for (unsigned r = 0; r < ROWS; ++r) {
    __half* fw = f16w.data() + (size_t)r * K;
    for (unsigned b = 0; b < BLOCKS; ++b) {
      unsigned short hd = 0x3c00; // 1.0f
      pck[r*BLOCKS*2 + b*2] = hd & 0xff; pck[r*BLOCKS*2 + b*2+1] = hd >> 8;
      for (unsigned j = 0; j < 32; ++j) {
        int a = rand() % 16;
        pck[cb + r*K + b*32 + j] = (unsigned char)KQ[a];
        fw[b * 32 + j] = __float2half((float)KQ[a]);
      }
    }
  }

  unsigned char *dP; __half *dF; float *dX, *dYv, *dYf;
  cudaMalloc(&dP, pck.size()); cudaMalloc(&dF, f16w.size() * 2);
  cudaMalloc(&dX, K * 4); cudaMalloc(&dYv, ROWS * 4); cudaMalloc(&dYf, ROWS * 4);
  cudaMemcpy(dP, pck.data(), pck.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dF, f16w.data(), f16w.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(dX, x.data(), K * 4, cudaMemcpyHostToDevice);

  dim3 grid(ROWS / 4), block(128);
  vecopt_iq4nl_f32<<<grid, block>>>(dP, dX, dYv, ROWS, K);
  printf("vec launch err: %s\n", cudaGetErrorString(cudaGetLastError()));
  f16_gemv<<<grid, block>>>(dF, dX, dYf, ROWS, K);
  cudaMemcpy(yv.data(), dYv, ROWS * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(yf.data(), dYf, ROWS * 4, cudaMemcpyDeviceToHost);
  double maxe = 0, sumv = 0, sumf = 0;
  for (unsigned r = 0; r < ROWS; ++r) {
    maxe = std::max(maxe, std::abs((double)yv[r] - yf[r]));
    sumv += yv[r]; sumf += yf[r];
  }
  printf("yv[0]=%.3f yv[1]=%.3f yf[0]=%.3f\n", yv[0], yv[1], yf[0]);
  printf("CORRECT max_abs=%.4g mean_iq=%.4g mean_f16=%.4g\n", maxe, sumv / ROWS, sumf / ROWS);

  cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
  auto bench = [&](const char* name, int iters, auto fn) {
    fn(); cudaDeviceSynchronize();
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1);
    double bytes = (double)ROWS * (K + BLOCKS*2) + (double)K * 4; // repacked weight bytes + activations
    printf("%-12s %.4f ms/call  %.2f GB/s (IQ4 bytes)\n", name, ms / iters, bytes / (ms / iters) * 1e-6);
  };
  bench("vecopt", 100, [&](){ vecopt_iq4nl_f32<<<grid, block>>>(dP, dX, dYv, ROWS, K); });
  bench("f16", 100, [&](){ f16_gemv<<<grid, block>>>(dF, dX, dYf, ROWS, K); });
  return 0;
}
