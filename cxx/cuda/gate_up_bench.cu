#include <cuda.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>

static const signed char KQ[16] = {
 -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
static CUmodule load(const char* p){
 FILE* f=fopen(p,"rb");fseek(f,0,SEEK_END);long n=ftell(f);rewind(f);
 std::vector<char> b(n);fread(b.data(),1,n,f);fclose(f);
 CUmodule m;CUresult r=cuModuleLoadData(&m,b.data());if(r){printf("load fail %d\n",r);exit(1);}return m;
}
static CUfunction fn(CUmodule m,const char* n){CUfunction f;if(cuModuleGetFunction(&f,m,n)){printf("fn fail %s\n",n);exit(1);}return f;}

int main(){
 cuInit(0);CUdevice d;cuDeviceGet(&d,0);CUcontext c;cuCtxCreate(&c,0,d);
 CUmodule mf=load("/tmp/opencode/cuda_test/matvec_warp.cubin");
 CUmodule mg=load("/tmp/opencode/cuda_test/gate_up_kernels.cubin");
 CUfunction ff=fn(mf,"matvec_f16_warp"), f2=fn(mg,"gemv_iq4_repack"), f3=fn(mg,"gemv_iq4_int8");
 const unsigned R=3072,K=1024,BK=K/32;
 std::mt19937 rng(42);std::uniform_real_distribution<float> u(-1,1);
 std::vector<float> w((size_t)R*K),rec((size_t)R*K),x(K),y((size_t)R);
 for(auto&v:w)v=u(rng);for(auto&v:x)v=u(rng);
 std::vector<__half> f16w(w.size());
 std::vector<unsigned char> rep((size_t)R*BK*20,0),int8w((size_t)R*BK*36,0);
 for(unsigned r=0;r<R;r++)for(unsigned b=0;b<BK;b++){
   float mx=0;for(unsigned i=0;i<32;i++)mx=fmaxf(mx,fabsf(w[r*K+b*32+i]));
   float scale=mx/127.f; __half sh=__float2half(scale);
   unsigned char* rp=rep.data()+((size_t)r*BK+b)*20;
   unsigned char* ip=int8w.data()+((size_t)r*BK+b)*36;
   std::memcpy(rp,&sh,2);std::memcpy(ip,&sh,2);
   for(unsigned j=0;j<32;j++){
     int best=0;float bd=1e30f;float q=w[r*K+b*32+j]/scale;
     for(int n=0;n<16;n++){float e=fabsf((float)KQ[n]-q);if(e<bd){bd=e;best=n;}}
     rec[r*K+b*32+j]=scale*(float)KQ[best];
     rp[4+(j>>1)] |= (unsigned char)((best&15)<<((j&1)*4));
     ip[4+j]=(signed char)KQ[best];
   }
 }
 // f16 buffer fill (separate loop; previous line only wrote last j)
 for(size_t i=0;i<w.size();i++) f16w[i]=__float2half(rec[i]);

 CUdeviceptr dw,dr,di,dx,dy[3];
 cuMemAlloc(&dw,f16w.size()*2);cuMemAlloc(&dr,rep.size());cuMemAlloc(&di,int8w.size());cuMemAlloc(&dx,K*4);
 for(int t=0;t<3;t++)cuMemAlloc(&dy[t],R*4);
 cuMemcpyHtoD(dw,f16w.data(),f16w.size()*2);cuMemcpyHtoD(dr,rep.data(),rep.size());
 cuMemcpyHtoD(di,int8w.data(),int8w.size());cuMemcpyHtoD(dx,x.data(),K*4);
 unsigned rr=R,kk=K;void* p[]={(void*)&dw,(void*)&dx,(void*)&dy[0],&rr,&kk};
 printf("variant        ms      GB/s    max_err      regs  localB\n");
 struct V{CUfunction f;void* wp;size_t bytes;const char* name;};
 V vs[]={{ff,(void*)&dw,f16w.size()*2,"f16-warp"},{f2,(void*)&dr,rep.size(),"iq4-repack"},{f3,(void*)&di,int8w.size(),"iq4-int8"}};
 for(int i=0;i<3;i++){
   void* par[]={vs[i].wp,(void*)&dx,(void*)&dy[i],&rr,&kk};
   CUresult r=cuLaunchKernel(vs[i].f,(R+3)/4,1,1,128,1,1,0,0,par,0);
   if(r){printf("launch fail %d\n",r);exit(1);}cuCtxSynchronize();
   std::vector<float> out(R);cuMemcpyDtoH(out.data(),dy[i],R*4);
   float err=0;for(unsigned r2=0;r2<R;r2++){double e=0;for(unsigned j=0;j<K;j++)e+=(double)rec[r2*K+j]*x[j];
     err=fmaxf(err,(float)fabs(out[r2]-(float)e));}
   cudaEvent_t s,e2;cudaEventCreate(&s);cudaEventCreate(&e2);cudaEventRecord(s);
   for(int it=0;it<100;it++)cuLaunchKernel(vs[i].f,(R+3)/4,1,1,128,1,1,0,0,par,0);
   cuCtxSynchronize();cudaEventRecord(e2);cudaEventSynchronize(e2);float ms;cudaEventElapsedTime(&ms,s,e2);
   int regs=0,local=0;cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,vs[i].f);
   cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,vs[i].f);
   printf("%-12s %7.4f %8.2f %.3e %8d %8d\n",vs[i].name,ms/100,
     (double)vs[i].bytes/(ms/100*1e6),err,regs,local);
 }
}
