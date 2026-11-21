# CUDA 12.9 / sm_50 (Maxwell, GTX 960M) build for the fused inference kernels.
# Point NVCC at a CUDA 12.9 toolkit if the default is older:
#   make -C cxx/cuda NVCC=/usr/local/cuda-12.9/bin/nvcc
NVCC ?= nvcc
NVCCFLAGS ?= -O3 --compiler-options=-fPIC
ARCH ?= sm_50

.PHONY: all clean
all: sm50_kernels.cubin

sm50_kernels.cubin: sm50_kernels.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -cubin -o $@ $<

clean:
	rm -f sm50_kernels.cubin
