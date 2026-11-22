#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>

static CUmodule load(const char* p){
  FILE* f=fopen(p,"rb"); fseek(f,0,SEEK_END); long n=ftell(f); rewind(f);
  std::vector<char> b(n); fread(b.data(),1,n,f); fclose(f);
  CUmodule m; CUresult r=cuModuleLoadData(&m,b.data());
  if(r){printf("load fail %d\n",r);exit(1);} return m;
}

int main(){
  cuInit(0); CUdevice d; cuDeviceGet(&d,0); CUcontext c; cuCtxCreate(&c,0,d);
  cublasHandle_t h; cublasCreate(&h);
  auto mod=load("/tmp/opencode/cuda_test/gemm_kernel.cubin");
  auto emod=load("/tmp/opencode/cuda_test/expand.cubin");
  CUfunction expandk; cuModuleGetFunction(&expandk,emod,"expand");
  CUfunction kern; cuModuleGetFunction(&kern,mod,"gemm_f16_f32");
  const unsigned M=105;
  struct Shape{const char* name; unsigned K,N;};
  Shape shapes[]={{"gate/up (1024->3072)",1024,3072},{"down (3072->1024)",3072,1024},
                  {"Q (1024->2048)",1024,2048},{"O (2048->1024)",2048,1024}};
  std::mt19937 rng(7); std::uniform_real_distribution<float> u(-1,1);
  printf("%-24s %10s %10s %10s %10s %10s\n","shape","custom ms","cuBLAS ms","expand ms","f16 status","max diff");
  for(auto sh:shapes){
    unsigned K=sh.K,N=sh.N;
    std::vector<float> A((size_t)M*K),Cf((size_t)N*K),C1((size_t)M*N,0),C2((size_t)M*N,0);
    std::vector<__half> Bh((size_t)N*K);
    for(auto&v:A)v=u(rng); for(auto&v:Cf)v=u(rng);
    for(size_t i=0;i<Cf.size();i++)Bh[i]=__float2half(Cf[i]);
    CUdeviceptr da,db,dc1,dc2,dc3;
    cuMemAlloc(&da,A.size()*4);cuMemAlloc(&db,Bh.size()*2);
    cuMemAlloc(&dc1,C1.size()*4);cuMemAlloc(&dc2,C2.size()*4);cuMemAlloc(&dc3,C1.size()*4);
    cuMemcpyHtoD(da,A.data(),A.size()*4);cuMemcpyHtoD(db,Bh.data(),Bh.size()*2);

    // custom kernel
    unsigned mm=M,nn=N,kk=K; void* p[]={(void*)&da,(void*)&db,(void*)&dc1,&mm,&nn,&kk};
    cudaEvent_t s,e; cudaEventCreate(&s);cudaEventCreate(&e);
    cudaEventRecord(s);
    for(int i=0;i<50;i++) cuLaunchKernel(kern,(N+31)/32,(M+31)/32,1,32,32,1,0,0,p,0);
    cuCtxSynchronize();cudaEventRecord(e);cudaEventSynchronize(e);float mt;cudaEventElapsedTime(&mt,s,e);

    // cuBLAS SGEMM f32 (expand B on host, upload)
    CUdeviceptr dbf; cuMemAlloc(&dbf,Cf.size()*4);
    unsigned exn=(unsigned)Cf.size();
    cudaEventRecord(s);
    void* epar[]={(void*)&db,(void*)&dbf,(void*)&exn};
    for(int i=0;i<50;i++) cuLaunchKernel(expandk,(exn+255)/256,1,1,256,1,1,0,0,epar,0);
    cudaDeviceSynchronize();cudaEventRecord(e);cudaEventSynchronize(e);float et;cudaEventElapsedTime(&et,s,e);
    float alpha=1,beta=0;
    cudaEventRecord(s);
    for(int i=0;i<50;i++) cublasSgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,(const float*)dbf,K,(const float*)da,K,&beta,(float*)dc2,N);
    cudaDeviceSynchronize();cudaEventRecord(e);cudaEventSynchronize(e);float ct;cudaEventElapsedTime(&ct,s,e);

    // cuBLAS fp16-input status
    cublasStatus_t st=cublasSgemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,(const void*)db,CUDA_R_16F,K,(const void*)da,CUDA_R_32F,K,&beta,(void*)dc3,CUDA_R_32F,N);

    cuMemcpyDtoH(C1.data(),dc1,C1.size()*4);cuMemcpyDtoH(C2.data(),dc2,C2.size()*4);
    float diff=0; for(size_t i=0;i<C1.size();i++) diff=fmaxf(diff,fabsf(C1[i]-C2[i]));
    printf("%-24s %10.4f %10.4f %10.4f %10d %10.3e\n",sh.name,mt/50,ct/50,et/50,(int)st,diff);
  }
}
