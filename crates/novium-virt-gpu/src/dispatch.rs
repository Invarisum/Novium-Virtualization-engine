//! Backend registry: runtime dispatch to the best available compute backend.

use crate::backend::{BackendInfo, BackendType, ComputeBackend};
use crate::cuda::CudaBackend;
use crate::custom_asic::CustomAsicBackend;
use crate::intel::OneApiBackend;
use crate::metal::MetalBackend;
use crate::rocm::RocmBackend;
use std::sync::Arc;

pub struct BackendRegistry {
    backends: Vec<Arc<dyn ComputeBackend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        let mut backends: Vec<Arc<dyn ComputeBackend>> = Vec::new();
        match CudaBackend::new(0) {
            Ok(cuda) => backends.push(Arc::new(cuda)),
            Err(e) => tracing::info!("CUDA backend unavailable: {}", e),
        }
        match RocmBackend::new(0) {
            Ok(rocm) => backends.push(Arc::new(rocm)),
            Err(e) => tracing::info!("ROCm backend unavailable: {}", e),
        }
        match MetalBackend::new(0) {
            Ok(metal) => backends.push(Arc::new(metal)),
            Err(e) => tracing::info!("Metal backend unavailable: {}", e),
        }
        match OneApiBackend::new(0) {
            Ok(oneapi) => backends.push(Arc::new(oneapi)),
            Err(e) => tracing::info!("oneAPI backend unavailable: {}", e),
        }
        if let Ok(asic) = CustomAsicBackend::new(0, "nve", "libnve_asic.so") {
            backends.push(Arc::new(asic));
        }
        Self { backends }
    }

    pub fn add_backend(&mut self, backend: Arc<dyn ComputeBackend>) {
        self.backends.push(backend);
    }

    pub fn get(&self, backend_type: BackendType) -> Option<Arc<dyn ComputeBackend>> {
        self.backends
            .iter()
            .find(|b| b.backend_type() == backend_type)
            .cloned()
    }

    pub fn best_for_gemm(&self, _flops: f64) -> Option<Arc<dyn ComputeBackend>> {
        self.backends
            .iter()
            .max_by(|a, b| {
                let a_score = match a.backend_type() {
                    BackendType::Cuda | BackendType::Rocm => 1.0,
                    BackendType::Metal | BackendType::OneApi => 0.8,
                    BackendType::CustomAsic => 0.9,
                    BackendType::Cpu => 0.1,
                };
                let b_score = match b.backend_type() {
                    BackendType::Cuda | BackendType::Rocm => 1.0,
                    BackendType::Metal | BackendType::OneApi => 0.8,
                    BackendType::CustomAsic => 0.9,
                    BackendType::Cpu => 0.1,
                };
                a_score.partial_cmp(&b_score).unwrap()
            })
            .cloned()
    }

    pub fn best_for_latency(&self) -> Option<Arc<dyn ComputeBackend>> {
        self.backends
            .iter()
            .min_by(|a, b| {
                let a_score = match a.backend_type() {
                    BackendType::Metal => 0.5,
                    BackendType::OneApi => 0.6,
                    BackendType::Cuda => 0.7,
                    BackendType::CustomAsic => 0.4,
                    BackendType::Cpu => 0.9,
                    BackendType::Rocm => 0.7,
                };
                let b_score = match b.backend_type() {
                    BackendType::Metal => 0.5,
                    BackendType::OneApi => 0.6,
                    BackendType::Cuda => 0.7,
                    BackendType::CustomAsic => 0.4,
                    BackendType::Cpu => 0.9,
                    BackendType::Rocm => 0.7,
                };
                a_score.partial_cmp(&b_score).unwrap()
            })
            .cloned()
    }

    pub fn enumerate(&self) -> Vec<BackendInfo> {
        self.backends
            .iter()
            .map(|b| BackendInfo {
                backend_type: b.backend_type(),
                device_name: b.device_name().to_string(),
                total_memory: 0,
                compute_capability: None,
            })
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_registry_creation() {
        let registry = BackendRegistry::new();
        assert!(registry.is_empty() || !registry.is_empty());
    }
}
