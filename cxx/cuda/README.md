# CUDA kernels for all NVIDIA GPUs

`fused_kernels.cu` implements the fused ops (RMSNorm, RoPE, SiLU-mul, paged
attention) once in CUDA C. `novium-virt-gpu/src/cuda.rs` additionally embeds
seven PTX kernels JIT-ed by the driver (no toolkit needed), including the
`matvec_f16_f32`, `rope_half_split_f32` and `add_f32` primitives used by the
full-device `GpuInferenceEngine`. The Makefile compiles it into a **fatbin**
containing native cubins for every architecture CUDA 12.9 supports:

| Family | Architectures |
| --- | --- |
| Maxwell | `sm_50`, `sm_52`, `sm_53` |
| Pascal | `sm_60`, `sm_61`, `sm_62` |
| Volta | `sm_70`, `sm_72` |
| Turing | `sm_75` |
| Ampere | `sm_80`, `sm_86`, `sm_87` |
| Ada | `sm_89` |
| Hopper | `sm_90` |
| Blackwell | `sm_100`, `sm_103`, `sm_120`, `sm_121` |

A `compute_50` PTX image is also embedded for forward compatibility with GPUs
newer than CUDA 12.9. GPUs older than Maxwell (Kepler/Fermi) cannot run CUDA
12.9 at all.

## Build

```sh
make -C cxx/cuda NVCC=/usr/local/cuda-12.9/bin/nvcc
```

Then build the Rust backend with the native path enabled:

```sh
cargo build -p novium-virt-gpu --features cuda-fatbin
```

The driver picks the cubin matching the current device via
`cuModuleLoadFatBinary`; if that fails, the backend falls back to the embedded
`sm_50` PTX, which the driver JITs on any CC >= 5.0 GPU. Default builds need
no CUDA toolkit and always use that PTX path.

Override `ARCHES` to build for a subset (e.g. an older local toolkit):

```sh
make -C cxx/cuda ARCHES="50 52 75 80 86"
```
