cmake_minimum_required(VERSION 3.16)
project(novium_virt_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Works both with `cmake -S cxx` and when included from a parent build.
set(NVE_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../include")
include_directories("${NVE_INCLUDE_DIR}")

add_library(novium_virt_cpp STATIC
  nve_dma.cc
  nve_kvcache.cc
)
target_include_directories(novium_virt_cpp PUBLIC "${NVE_INCLUDE_DIR}")

# Optional NVIDIA kernels. Off by default: the Rust backend JITs embedded PTX
# and needs no CUDA toolkit. Enable when building native kernels on Linux:
#   cmake -S cxx -B build-cxx -DNVE_BUILD_CUDA=ON -DNVE_CUDA_ARCH=50
option(NVE_BUILD_CUDA "Build the CUDA inference kernels" OFF)
set(NVE_CUDA_ARCH "50" CACHE STRING "NVIDIA architecture (50 = GTX 960M)")

if(NVE_BUILD_CUDA)
  enable_language(CUDA)
  add_library(nve_cuda STATIC cuda/fused_kernels.cu)
  target_compile_options(nve_cuda PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets;-gencode=arch=compute_${NVE_CUDA_ARCH},code=sm_${NVE_CUDA_ARCH}>"
  )
endif()
