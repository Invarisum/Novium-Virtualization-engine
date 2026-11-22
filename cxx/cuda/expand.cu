#include <cuda_fp16.h>
extern "C" __global__ void expand(const __half* __restrict__ in, float* __restrict__ out, unsigned n){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) out[i]=__half2float(in[i]);
}
