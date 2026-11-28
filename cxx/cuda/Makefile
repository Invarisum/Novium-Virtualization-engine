# Multi-architecture CUDA build for the fused inference kernels.
# Target toolkit: CUDA 12.9. Point NVCC at it if nvcc on PATH is older:
#   make -C cxx/cuda NVCC=/usr/local/cuda-12.9/bin/nvcc
#
# The fatbin holds native cubins for every NVIDIA GPU supported by CUDA 12.9
# plus a compute_50 PTX image for forward compatibility. cuModuleLoadFatBinary
# selects the right image at runtime; the Rust backend accepts it via the
# `cuda-fatbin` feature and otherwise JITs the embedded sm_50 PTX.

NVCC ?= nvcc

# Real architectures: Maxwell (5.0) -> Blackwell (12.1).
ARCHES ?= 50 52 53 60 61 62 70 72 75 80 86 87 89 90 100 103 120 121
PTX_ARCH ?= 50

GENCODE := $(foreach a,$(ARCHES),-gencode=arch=compute_$(a),code=sm_$(a)) \
           -gencode=arch=compute_$(PTX_ARCH),code=compute_$(PTX_ARCH)
NVCCFLAGS ?= -O3 -Wno-deprecated-gpu-targets $(GENCODE)

.PHONY: all fatbin cubin clean
all: kernels.fatbin kernels.cubin

# kernels.fatbin is consumed by include_bytes! when the cuda-fatbin feature is on.
fatbin: kernels.fatbin
kernels.fatbin: fused_kernels.cu
	$(NVCC) -fatbin $(NVCCFLAGS) -o $@ $<

# A single-arch cubin for v2 kernels; cuModuleLoadData accepts it directly.
kernels.cubin: fused_kernels.cu
	$(NVCC) -O3 -Wno-deprecated-gpu-targets -arch=sm_75 -cubin -o $@ $<

# Optional single-arch cubin for direct cuModuleLoadData on a GTX 960M.
cubin: fused_kernels.cubin
fused_kernels.cubin: fused_kernels.cu
	$(NVCC) -O3 -Wno-deprecated-gpu-targets -arch=sm_50 -cubin -o $@ $<

clean:
	rm -f kernels.fatbin fused_kernels.cubin
