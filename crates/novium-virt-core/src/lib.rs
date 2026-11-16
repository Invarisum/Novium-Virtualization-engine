//! Core types: heterogeneous device mesh, memory-bandwidth fabric, workload IR.
use serde::{Deserialize, Serialize};

/// ISA / accelerator class of one physical node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arch { X86_64, Arm64, Riscv64, CudaGpu, RocmGpu, EdgeNpu, CustomAsic }

fn default_network_group() -> usize { 0 }
fn default_load_factor() -> f64 { 0.0 }
fn default_same_network_comm() -> bool { true }

/// One physical device behind the virtual mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceSpec {
    pub id: String,
    pub arch: Arch,
    pub tflops: f64,
    pub vram_mb: u64,
    /// sustained HBM/DDR bandwidth in MB/s
    pub mem_bw_mbps: f64,
    /// interconnect latency in microseconds (PCIe hop / RDMA RTT)
    pub latency_us: f64,
    pub numa_node: i32,
    pub pcie_addr: Option<String>,
    /// Network group ID - devices with the same value are on the same network
    /// and can share load more efficiently with lower overhead.
    #[serde(default = "default_network_group")]
    pub network_group: usize,
    /// Device load factor (0.0 = idle, 1.0 = fully loaded)
    #[serde(default = "default_load_factor")]
    pub load_factor: f64,
    /// Whether device supports fast same-network communication
    #[serde(default = "default_same_network_comm")]
    pub supports_same_network_comm: bool,
}

impl DeviceSpec {
    /// Roofline-ish cost model (ms) for `flops` + `bytes` moved.
    /// Kept for backward compatibility.
    pub fn cost_ms(&self, flops: f64, bytes: u64) -> f64 {
        let compute = flops / (self.tflops * 1e12) * 1e3;
        let mem = bytes as f64 / (self.mem_bw_mbps * 1e6) * 1e3;
        compute.max(mem) + self.latency_us / 1e3
    }

    /// Network- and load-aware cost model for same-connection load sharing.
    pub fn cost_ms_networked(&self, flops: f64, bytes: u64, request_group: usize, extra_load: f64) -> f64 {
        let base = self.cost_ms(flops, bytes);
        let load_penalty = 1.0 + (self.load_factor + extra_load) * 2.0;
        let net_penalty = if request_group == self.network_group { 1.0 } else { 2.0 };
        let fast_path = if request_group == self.network_group && self.supports_same_network_comm {
            0.8
        } else {
            1.0
        };
        base * load_penalty * net_penalty * fast_path
    }

    /// Convenience constructor filling network fields with fast-path defaults.
    #[allow(clippy::too_many_arguments)]
    pub fn with_network(
        id: impl Into<String>,
        arch: Arch,
        tflops: f64,
        vram_mb: u64,
        mem_bw_mbps: f64,
        latency_us: f64,
        numa_node: i32,
        pcie_addr: Option<String>,
        network_group: usize,
    ) -> Self {
        Self {
            id: id.into(),
            arch,
            tflops,
            vram_mb,
            mem_bw_mbps,
            latency_us,
            numa_node,
            pcie_addr,
            network_group,
            load_factor: 0.0,
            supports_same_network_comm: true,
        }
    }
}

/// Virtual mesh: many chips presented as one pool with seamless migration.
#[derive(Debug, Default, Clone)]
pub struct DeviceMesh { pub devices: Vec<DeviceSpec> }

impl DeviceMesh {
    pub fn new(devices: Vec<DeviceSpec>) -> Self { Self { devices } }
    pub fn best_for(&self, flops: f64, bytes: u64, prefer: Affinity) -> Option<usize> {
        self.devices.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let score = |d: &DeviceSpec| -> f64 {
                    let compute = flops / (d.tflops * 1e12) * 1e3;
                    let mem = bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3;
                    let lat = d.latency_us / 1e3;
                    match prefer {
                        Affinity::MinLatency => (lat * 5000.0 + mem * 0.5 + compute * 0.2)
                            * if d.arch == Arch::EdgeNpu { 0.6 } else { 1.0 },
                        Affinity::MaxFlops => {
                            let c = compute.max(mem) + lat;
                            c * if matches!(d.arch,
                                Arch::CudaGpu | Arch::RocmGpu | Arch::CustomAsic) { 0.6 } else { 1.0 }
                        }
                        Affinity::MaxMemBw => mem + lat,
                        Affinity::Any => compute.max(mem) + lat,
                    }
                };
                score(a).partial_cmp(&score(b)).unwrap()
            })
            .map(|(i, _)| i)
    }

    /// Network-aware best device: prefers same network_group with low load.
    pub fn best_for_network(
        &self,
        flops: f64,
        bytes: u64,
        prefer: Affinity,
        request_group: usize,
    ) -> Option<usize> {
        self.devices.iter().enumerate()
            .min_by(|(_, a), (_, b)| {
                let score = |d: &DeviceSpec| -> f64 {
                    let base = match prefer {
                        Affinity::MinLatency => {
                            let compute = flops / (d.tflops * 1e12) * 1e3;
                            let mem = bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3;
                            (d.latency_us / 1e3 * 5000.0 + mem * 0.5 + compute * 0.2)
                                * if d.arch == Arch::EdgeNpu { 0.6 } else { 1.0 }
                        }
                        Affinity::MaxFlops => {
                            let compute = flops / (d.tflops * 1e12) * 1e3;
                            let mem = bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3;
                            let c = compute.max(mem) + d.latency_us / 1e3;
                            c * if matches!(d.arch,
                                Arch::CudaGpu | Arch::RocmGpu | Arch::CustomAsic) { 0.6 } else { 1.0 }
                        }
                        Affinity::MaxMemBw => {
                            bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3 + d.latency_us / 1e3
                        }
                        Affinity::Any => d.cost_ms(flops, bytes),
                    };
                    d.cost_ms_networked(flops, bytes, request_group, 0.0).min(base * 2.0).max(base * 0.5)
                        * if d.network_group == request_group && d.supports_same_network_comm { 0.7 } else { 1.3 }
                        * (1.0 + d.load_factor)
                };
                score(a).partial_cmp(&score(b)).unwrap()
            })
            .map(|(i, _)| i)
    }

    /// All devices on the same network/connection for shared-load inference.
    pub fn devices_on_network(&self, network_group: usize) -> Vec<(usize, &DeviceSpec)> {
        self.devices.iter().enumerate()
            .filter(|(_, d)| d.network_group == network_group)
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Affinity { MaxFlops, MinLatency, MaxMemBw, Any }

/// One phase of an AI workload (prefill, decode, embed...).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseSpec {
    pub name: String,
    pub flops: f64,
    pub bytes: u64,
    pub affinity: Affinity,
}

/// Whole AI workload submitted unchanged by the app developer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Workload {
    pub name: String,
    pub phases: Vec<PhaseSpec>,
}

/// Scheduler output: which phase runs where + migration cost.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlicePlan {
    pub phase: String,
    pub device_id: String,
    pub device_index: usize,
    pub expect_ms: f64,
    pub migrate_bytes: u64,
    /// Real cycle count when the phase ran on the emulator-backed virtual
    /// accelerator (runtime toggle on); `None` on the analytical path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emu_cycles: Option<u64>,
}

/// Token-bucket memory-bandwidth governor shared across chips.
#[derive(Debug)]
pub struct MemoryFabric {
    pub total_cap_mbps: f64,
    pub per_device_cap: Vec<f64>,
}

impl MemoryFabric {
    pub fn fair_share(mesh: &DeviceMesh, total_cap_mbps: f64) -> Self {
        let sum: f64 = mesh.devices.iter().map(|d| d.mem_bw_mbps).sum::<f64>().max(1.0);
        let per = mesh.devices.iter()
            .map(|d| total_cap_mbps * d.mem_bw_mbps / sum).collect();
        Self { total_cap_mbps, per_device_cap: per }
    }
}
