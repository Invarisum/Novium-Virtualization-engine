//! Compute backends for NVE. CUDA is the validated accelerator path; ROCm,
//! Metal, oneAPI and custom-ASIC backends are kept for hardware that has not
//! been wired up yet. Device libraries are loaded dynamically so the crate
//! builds without any vendor SDK, and every device op has a host fallback.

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
pub mod v2;
pub mod virtual_memory;

pub use backend::{BackendType, ComputeBackend};
pub use buffer::DmaBuf;
pub use cpu_backend::CpuBackend;
pub use cuda::CudaBackend;
pub use custom_asic::CustomAsicBackend;
pub use dispatch::{enumerate_devices, is_integrated, BackendRegistry};
pub use intel::OneApiBackend;
pub use kv_pool::{GpuBlockId, GpuKvPool};
pub use metal::MetalBackend;
pub use rocm::RocmBackend;
pub use virtual_memory::{VirtualMemory, VmPage, VmStats};
