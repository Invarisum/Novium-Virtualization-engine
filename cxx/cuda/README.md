# CUDA kernels for all NVIDIA GPUs

## Prefill GEMM benchmark (M=105, GTX 960M)

`gemm_kernel.cu` is the current prefill GEMM: a custom 32x32 tiled CUDA C
kernel with f32 activations, f16 row-major weights (`B^T`), and f32 output —
no cuBLAS. At M=105 (ms per call):

| shape (K→N) | custom | cuBLAS SGEMM (f32) | GPU f16→f32 expansion | cuBLAS f16-input |
|---|---:|---:|---:|---:|
| 1024→3072 (gate/up) | 8.39 | 0.76 | 0.29 | status 15 (unsupported on sm_50) |
| 3072→1024 (down) | 8.31 | 1.20 | 0.30 | unsupported |
| 1024→2048 (Q) | 5.55 | 0.54 | 0.20 | unsupported |
| 2048→1024 (O) | 5.54 | 0.83 | 0.20 | unsupported |

Custom and cuBLAS SGEMM outputs match (0–1.6e-4) when both use the expanded
f32 weights. Expansion uses a small GPU kernel; a bounded per-GEMM f32 scratch
keeps VRAM within the 2 GB card. This is the measured opportunity for the
remaining ~165 ms of prefill time.

## Gate/up GEMV microbenchmark (IQ4_NL, GTX 960M)

`gate_up_kernels.cu` + `gate_up_bench.cu` compare three GEMV formats for the
real `blk.0.ffn_gate.weight` / `ffn_up.weight` shape (`[1024,3072]`, IQ4_NL):

| variant | ms | GB/s | regs (spills) | max err |
|---|---:|---:|---:|---:|
| f16 warp (engine baseline) | 0.133 | 47.3 | 24 (0) | 7.4e-3 |
| repacked IQ4_NL, codebook | 0.312 | 6.3 | 32 (0) | 7.0e-3 |
| expanded INT8 codebook + f16 scale | 0.382 | 9.3 | 32 (0) | 7.0e-3 |

Maxwell has no integer dot product; nibble unpack and codebook lookup cost more
than the saved bytes, so the f16 baseline wins. Do not add a second resident
weight copy for these variants: 1.2 GB f16 + 0.7 GB int8 would not fit in 2 GB.

`crates/novium-virt-llm/examples/check_types.rs` prints the GGUF tensor types.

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
