//! NVIDIA CUDA compute backend for NVE.
//!
//! The accelerator path is CUDA-only. Device libraries are loaded dynamically
//! so the crate still builds on machines without the NVIDIA driver; every
//! device op falls back to verified host math when CUDA is unavailable.

pub mod backend;
pub mod buffer;
pub mod cpu_backend;
pub mod cuda;
pub mod dispatch;
pub mod kv_pool;
pub mod virtual_memory;

pub use backend::ComputeBackend;
pub use buffer::DmaBuf;
pub use cpu_backend::CpuBackend;
pub use cuda::CudaBackend;
pub use dispatch::{enumerate_devices, is_integrated, BackendRegistry};
pub use kv_pool::{GpuBlockId, GpuKvPool};
pub use virtual_memory::{VirtualMemory, VmPage, VmStats};
