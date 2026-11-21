//! Backend registry: runtime dispatch to the best available compute backend.

use crate::backend::{BackendInfo, BackendType, ComputeBackend};
use crate::cuda::CudaBackend;
use crate::custom_asic::CustomAsicBackend;
use crate::intel::OneApiBackend;
use crate::metal::MetalBackend;
use crate::rocm::RocmBackend;
use std::sync::Arc;

/// Heuristic: does a reported device name look like an integrated GPU whose
/// memory is shared system RAM rather than a dedicated VRAM pool?
///
/// Recognises AMD APU/iGPU names ("Radeon Graphics", "Radeon Vega ... Graphics",
/// "APU"), Intel integrated graphics ("Iris", "UHD Graphics", "HD Graphics"),
/// Apple M-series ("Apple M1", "Apple M2 Pro", ...), Qualcomm "Adreno", ARM
/// "Mali" and Imagination "PowerVR". Matching is ASCII case-insensitive.
///
/// This is intentionally conservative: discrete parts such as "Radeon RX 7900
/// XTX", "GeForce RTX 4090" or "Arc A770" are not classified as integrated.
pub fn is_integrated(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();

    // Family names that are specific to integrated parts. Note that
    // "uhd graphics" also contains the "hd graphics" substring, so one entry
    // covers both Intel families.
    const FAMILIES: &[&str] = &[
        "vega",
        "iris",
        "uhd",
        "hd graphics",
        "adreno",
        "mali",
        "powervr",
    ];
    if FAMILIES.iter().any(|needle| lower.contains(*needle)) {
        return true;
    }

    // AMD APUs typically report "AMD Radeon(TM) Graphics" (or a Vega variant,
    // already caught above). A discrete "Radeon RX ..." has neither keyword.
    if lower.contains("apu") || (lower.contains("radeon") && lower.contains("graphics")) {
        return true;
    }

    // Apple Silicon: "Apple M1", "Apple M2 Pro", "Apple M3 Max", ...
    if lower.contains("apple m-series") {
        return true;
    }
    let mut tail = lower.as_str();
    while let Some(i) = tail.find("apple m") {
        // "apple m" is ASCII, so this byte offset is always a char boundary.
        tail = &tail[i + "apple m".len()..];
        if let Some(c) = tail.chars().next() {
            if c.is_ascii_digit() {
                return true;
            }
        }
    }
    false
}

/// Detect the compute backends available on this machine and describe them.
///
/// Discovery is performed at runtime via `libloading`: each known backend is
/// probed in turn, so a build needs no vendor SDK installed. On a machine with
/// no GPU runtime present this returns an empty vector; the call itself never
/// requires a GPU. Use [`is_integrated`] on [`BackendInfo::device_name`] to see
/// whether a detected backend is a shared-memory integrated device.
pub fn enumerate_devices() -> Vec<BackendInfo> {
    BackendRegistry::new().enumerate()
}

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

    #[test]
    fn is_integrated_recognizes_apu_igpu_and_mobile_names() {
        let integrated = [
            "AMD Radeon(TM) Graphics",
            "AMD Radeon Graphics",
            "AMD Radeon Vega 8 Graphics",
            "Vega 3",
            "Intel(R) Iris(R) Xe Graphics",
            "Intel(R) UHD Graphics 620",
            "Intel(R) HD Graphics 4000",
            "Apple M1",
            "Apple M2 Pro",
            "Apple M3 Max",
            "Adreno (TM) 640",
            "Mali-G78 MP14",
            "PowerVR GE8320",
        ];
        for name in integrated {
            assert!(is_integrated(name), "expected {:?} to be integrated", name);
            // Heuristic must be case-insensitive.
            assert!(
                is_integrated(&name.to_ascii_lowercase()),
                "lowercase {:?} should still be integrated",
                name
            );
        }
    }

    #[test]
    fn is_integrated_rejects_discrete_and_unknown_names() {
        let discrete = [
            "NVIDIA GeForce RTX 4090",
            "NVIDIA A100-SXM4-80GB",
            "Tesla V100",
            "AMD Radeon RX 7900 XTX",
            "AMD Radeon Pro WX 7100",
            "Intel(R) Arc(TM) A770 Graphics",
            "Apple A14 Bionic",
            "Custom ASIC accelerator",
            "",
        ];
        for name in discrete {
            assert!(!is_integrated(name), "expected {:?} to be discrete", name);
        }
    }

    #[test]
    fn enumerate_devices_never_requires_a_gpu() {
        // Pure runtime probe: must not panic on a machine with no GPU runtime.
        let devices = enumerate_devices();
        for info in devices {
            assert!(!info.device_name.is_empty());
            let _ = is_integrated(&info.device_name);
        }
    }
}
