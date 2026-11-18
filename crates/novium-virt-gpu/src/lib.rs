//! GPU compute backend: vendor-neutral trait with CUDA/ROCm/Metal/oneAPI implementations.
//! Dynamic loading via libloading so the crate builds without GPU libraries installed.

pub mod backend;
pub mod buffer;
pub mod cpu_backend;
pub mod cuda;
pub mod custom_asic;
pub mod dispatch;
pub mod intel;
pub mod kv_pool;
pub mod metal;
pub mod rocm;
pub mod virtual_memory;

pub use backend::ComputeBackend;
pub use buffer::DmaBuf;
pub use cpu_backend::CpuBackend;
pub use dispatch::{enumerate_devices, is_integrated, BackendRegistry};
pub use kv_pool::{GpuBlockId, GpuKvPool};
pub use virtual_memory::{VirtualMemory, VmPage, VmStats};
