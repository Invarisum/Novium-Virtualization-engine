//! Core types: heterogeneous device mesh, memory-bandwidth fabric, workload IR.

pub mod edge;
pub use edge::{estimate_kv_bytes, fits_in_memory, EdgeProfile, EdgeTier};

use serde::{Deserialize, Serialize};

/// ISA / accelerator class of one physical node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arch {
    X86_64,
    Arm64,
    Riscv64,
    CudaGpu,
    RocmGpu,
    /// Integrated GPU sharing system RAM with the host (AMD APU, Intel Iris/UHD,
    /// Apple M-series, mobile Adreno/Mali/PowerVR, ...). Treated as a GPU for
    /// compute affinity but has no dedicated VRAM of its own.
    IntegratedGpu,
    EdgeNpu,
    CustomAsic,
}

/// Sentinel reported as `DeviceSpec::vram_mb` for integrated GPUs: their memory
/// is shared system RAM rather than a fixed, dedicated VRAM pool. Consumers can
/// detect it by comparing against this constant; ordinary devices report a
/// concrete megabyte count instead.
pub const SHARED_SYSTEM_RAM_MB: u64 = u64::MAX;

fn default_network_group() -> usize {
    0
}
fn default_load_factor() -> f64 {
    0.0
}
fn default_same_network_comm() -> bool {
    true
}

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
    pub fn cost_ms_networked(
        &self,
        flops: f64,
        bytes: u64,
        request_group: usize,
        extra_load: f64,
    ) -> f64 {
        let base = self.cost_ms(flops, bytes);
        let load_penalty = 1.0 + (self.load_factor + extra_load) * 2.0;
        let net_penalty = if request_group == self.network_group {
            1.0
        } else {
            2.0
        };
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

    /// Whether this device is an integrated GPU whose memory is shared with
    /// system RAM instead of being a dedicated VRAM pool.
    pub fn is_integrated(&self) -> bool {
        self.arch == Arch::IntegratedGpu
    }

    /// Convenience constructor for an integrated GPU (AMD APU, Intel Iris/UHD,
    /// Apple M-series, Adreno/Mali/PowerVR, ...).
    ///
    /// Integrated GPUs have no dedicated VRAM: `vram_mb` is set to
    /// [`SHARED_SYSTEM_RAM_MB`] to report shared-RAM semantics, and there is no
    /// PCIe address. The device is assumed to share the host's NUMA node 0 and
    /// to be on the default network group with fast-path communication.
    pub fn integrated(
        id: impl Into<String>,
        tflops: f64,
        mem_bw_mbps: f64,
        latency_us: f64,
    ) -> Self {
        Self {
            id: id.into(),
            arch: Arch::IntegratedGpu,
            tflops,
            vram_mb: SHARED_SYSTEM_RAM_MB,
            mem_bw_mbps,
            latency_us,
            numa_node: 0,
            pcie_addr: None,
            network_group: 0,
            load_factor: 0.0,
            supports_same_network_comm: true,
        }
    }
}

/// Virtual mesh: many chips presented as one pool with seamless migration.
#[derive(Debug, Default, Clone)]
pub struct DeviceMesh {
    pub devices: Vec<DeviceSpec>,
}

impl DeviceMesh {
    pub fn new(devices: Vec<DeviceSpec>) -> Self {
        Self { devices }
    }
    pub fn best_for(&self, flops: f64, bytes: u64, prefer: Affinity) -> Option<usize> {
        self.devices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let score = |d: &DeviceSpec| -> f64 {
                    let compute = flops / (d.tflops * 1e12) * 1e3;
                    let mem = bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3;
                    let lat = d.latency_us / 1e3;
                    match prefer {
                        Affinity::MinLatency => {
                            (lat * 5000.0 + mem * 0.5 + compute * 0.2)
                                * if d.arch == Arch::EdgeNpu { 0.6 } else { 1.0 }
                        }
                        Affinity::MaxFlops => {
                            let c = compute.max(mem) + lat;
                            c * if matches!(
                                d.arch,
                                Arch::CudaGpu
                                    | Arch::RocmGpu
                                    | Arch::IntegratedGpu
                                    | Arch::CustomAsic
                            ) {
                                0.6
                            } else {
                                1.0
                            }
                        }
                        Affinity::MaxMemBw => mem + lat,
                        Affinity::Any => compute.max(mem) + lat,
                    }
                };
                score(a).partial_cmp(&score(b)).unwrap()
            })
            .map(|(i, _)| i)
    }

    /// Thermal- and power-aware device selection.
    ///
    /// Uses the exact same base scoring as [`DeviceMesh::best_for`], but
    /// divides each candidate's cost by [`ThermalPolicy::score`] computed from
    /// that device's live telemetry. Since lower cost wins, hot/throttled
    /// devices (small multiplier) get a higher effective cost and lose ties.
    pub fn best_for_thermal(
        &self,
        flops: f64,
        bytes: u64,
        prefer: Affinity,
        source: &dyn ThermalSource,
        policy: &ThermalPolicy,
    ) -> Option<usize> {
        self.devices
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let score = |d: &DeviceSpec| -> f64 {
                    let compute = flops / (d.tflops * 1e12) * 1e3;
                    let mem = bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3;
                    let lat = d.latency_us / 1e3;
                    let base = match prefer {
                        Affinity::MinLatency => {
                            (lat * 5000.0 + mem * 0.5 + compute * 0.2)
                                * if d.arch == Arch::EdgeNpu { 0.6 } else { 1.0 }
                        }
                        Affinity::MaxFlops => {
                            let c = compute.max(mem) + lat;
                            c * if matches!(
                                d.arch,
                                Arch::CudaGpu
                                    | Arch::RocmGpu
                                    | Arch::IntegratedGpu
                                    | Arch::CustomAsic
                            ) {
                                0.6
                            } else {
                                1.0
                            }
                        }
                        Affinity::MaxMemBw => mem + lat,
                        Affinity::Any => compute.max(mem) + lat,
                    };
                    let reading = source.read(&d.id);
                    let thermal = policy.score(d, reading.as_ref()) as f64;
                    base / thermal.max(0.05)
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
        self.devices
            .iter()
            .enumerate()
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
                            c * if matches!(
                                d.arch,
                                Arch::CudaGpu
                                    | Arch::RocmGpu
                                    | Arch::IntegratedGpu
                                    | Arch::CustomAsic
                            ) {
                                0.6
                            } else {
                                1.0
                            }
                        }
                        Affinity::MaxMemBw => {
                            bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3 + d.latency_us / 1e3
                        }
                        Affinity::Any => d.cost_ms(flops, bytes),
                    };
                    let net_penalty = if d.network_group == request_group {
                        1.0
                    } else {
                        2.0
                    };
                    let fast_path =
                        if d.network_group == request_group && d.supports_same_network_comm {
                            0.8
                        } else {
                            1.0
                        };
                    base * net_penalty * fast_path * (1.0 + d.load_factor)
                };
                score(a).partial_cmp(&score(b)).unwrap()
            })
            .map(|(i, _)| i)
    }

    /// All devices on the same network/connection for shared-load inference.
    pub fn devices_on_network(&self, network_group: usize) -> Vec<(usize, &DeviceSpec)> {
        self.devices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.network_group == network_group)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Thermal / power-aware placement
// ---------------------------------------------------------------------------

/// One thermal/power telemetry sample for a single physical device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalReading {
    pub device_id: String,
    /// Temperature in degrees Celsius.
    pub temp_c: f32,
    /// Instantaneous power draw in Watts.
    pub power_w: f32,
    /// Whether the device is currently thermally throttled.
    pub throttled: bool,
}

/// Abstraction over a per-device thermal/power telemetry source.
///
/// Implementations only need to map a mesh device id to an optional
/// [`ThermalReading`]; returning `None` means "no data", which the
/// [`ThermalPolicy`] treats as the coolest possible case.
pub trait ThermalSource: Send + Sync {
    fn read(&self, device_id: &str) -> Option<ThermalReading>;
}

/// Thermal source backed by the Linux sysfs thermal subsystem.
///
/// On Linux this reads `/sys/class/thermal/thermal_zone*/temp`, whose values
/// are reported in milli-degrees Celsius and are divided by 1000 to obtain
/// degrees Celsius. Thermal zones are sorted by their numeric suffix and
/// mapped to a device via the trailing digits of its id (e.g. `cuda:2` -> zone
/// 2); ids without digits use zone 0. Sysfs thermal zones do not expose a
/// standard power or throttle signal, so `power_w` is reported as `0.0` and
/// `throttled` as `false` — power-cap penalties require a custom
/// [`ThermalSource`].
///
/// Fallback: on non-Linux targets (notably Windows) there is no sysfs
/// thermal hierarchy, so `read` always returns `None`. Thermal-aware
/// selection then degrades gracefully to the ordinary, unpenalized
/// [`DeviceMesh::best_for`] behaviour.
#[derive(Debug, Default, Clone, Copy)]
pub struct SysfsThermalSource;

#[cfg(target_os = "linux")]
fn trailing_index(s: &str) -> Option<usize> {
    // Trailing ASCII digits are single-byte, so slicing at this byte offset
    // cannot split a UTF-8 code point.
    let n = s.bytes().rev().take_while(|b| b.is_ascii_digit()).count();
    if n == 0 {
        None
    } else {
        s[s.len() - n..].parse::<usize>().ok()
    }
}

impl ThermalSource for SysfsThermalSource {
    #[cfg(target_os = "linux")]
    fn read(&self, device_id: &str) -> Option<ThermalReading> {
        use std::fs;

        let mut zones: Vec<(usize, std::path::PathBuf)> = fs::read_dir("/sys/class/thermal")
            .ok()?
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                let idx = name.strip_prefix("thermal_zone")?.parse::<usize>().ok()?;
                Some((idx, entry.path()))
            })
            .collect();
        zones.sort_by_key(|(idx, _)| *idx);
        if zones.is_empty() {
            return None;
        }

        let wanted = trailing_index(device_id).unwrap_or(0);
        let (_, zone) = &zones[wanted % zones.len()];
        let milli = fs::read_to_string(zone.join("temp")).ok()?;
        let temp_c = milli.trim().parse::<f32>().ok()? / 1000.0;
        if !temp_c.is_finite() {
            return None;
        }

        Some(ThermalReading {
            device_id: device_id.to_string(),
            temp_c,
            power_w: 0.0,
            throttled: false,
        })
    }

    #[cfg(not(target_os = "linux"))]
    fn read(&self, _device_id: &str) -> Option<ThermalReading> {
        // No sysfs thermal hierarchy outside Linux (documented fallback).
        None
    }
}

/// Tunable policy that converts thermal/power telemetry into a placement
/// multiplier in the closed range `[0.05, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalPolicy {
    /// Temperature at which the device is considered too hot.
    pub throttle_temp_c: f32,
    /// Soft power budget; reported power above this is penalized.
    pub max_power_w: f32,
}

impl Default for ThermalPolicy {
    fn default() -> Self {
        Self {
            throttle_temp_c: 80.0,
            max_power_w: f32::MAX,
        }
    }
}

impl ThermalPolicy {
    /// Deterministic, smooth placement multiplier for one device.
    ///
    /// The multiplier starts at `1.0` and is reduced by four independent,
    /// monotonically non-increasing factors:
    ///   * device load (busy chips run hotter),
    ///   * temperature (flat below `throttle_temp_c - 20`, smoothly ramping to
    ///     0.6 at the throttle point, then decaying smoothly beyond it),
    ///   * the `throttled` flag (bounded discrete penalty),
    ///   * power draw above `max_power_w` (smooth `cap / actual` ratio).
    ///
    /// The result is clamped to `[0.05, 1.0]`; missing readings and non-finite
    /// inputs never panic and simply contribute no thermal penalty.
    pub fn score(&self, device: &DeviceSpec, reading: Option<&ThermalReading>) -> f32 {
        const FLOOR: f32 = 0.05;
        const CEIL: f32 = 1.0;

        let mut multiplier = 1.0f32;

        // Busy devices tend to run hotter: mild, continuous load penalty.
        let load = device.load_factor.clamp(0.0, 1.0) as f32;
        multiplier *= 1.0 - 0.25 * load;

        if let Some(r) = reading {
            if r.temp_c.is_finite() {
                let cool = (self.throttle_temp_c - 20.0).max(0.0);
                let span = (self.throttle_temp_c - cool).max(1e-3);
                if r.temp_c > cool {
                    if r.temp_c <= self.throttle_temp_c {
                        // Smoothstep ramp: 1.0 -> 0.6 between cool and throttle.
                        let t = ((r.temp_c - cool) / span).clamp(0.0, 1.0);
                        let smooth = t * t * (3.0 - 2.0 * t);
                        multiplier *= 1.0 - 0.4 * smooth;
                    } else {
                        // Smooth hyperbolic decay beyond the throttle point.
                        let over = (r.temp_c - self.throttle_temp_c).max(0.0);
                        multiplier *= 0.6 / (1.0 + over / self.throttle_temp_c.max(1.0));
                    }
                }
            }

            if r.throttled {
                multiplier *= 0.5;
            }

            if r.power_w.is_finite()
                && self.max_power_w.is_finite()
                && self.max_power_w > 0.0
                && r.power_w > self.max_power_w
            {
                multiplier *= (self.max_power_w / r.power_w).max(0.1);
            }
        }

        if !multiplier.is_finite() {
            return CEIL;
        }
        multiplier.clamp(FLOOR, CEIL)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Affinity {
    MaxFlops,
    MinLatency,
    MaxMemBw,
    Any,
}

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
        let sum: f64 = mesh
            .devices
            .iter()
            .map(|d| d.mem_bw_mbps)
            .sum::<f64>()
            .max(1.0);
        let per = mesh
            .devices
            .iter()
            .map(|d| total_cap_mbps * d.mem_bw_mbps / sum)
            .collect();
        Self {
            total_cap_mbps,
            per_device_cap: per,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integrated_helper_and_constructor() {
        let igpu = DeviceSpec::integrated("igpu0", 2.0, 50_000.0, 1.0);
        assert!(igpu.is_integrated());
        assert_eq!(igpu.arch, Arch::IntegratedGpu);
        assert_eq!(igpu.vram_mb, SHARED_SYSTEM_RAM_MB);
        assert!(igpu.pcie_addr.is_none());
        assert_eq!(igpu.numa_node, 0);

        let discrete =
            DeviceSpec::with_network("cuda0", Arch::CudaGpu, 2.0, 8192, 50_000.0, 1.0, 0, None, 0);
        assert!(!discrete.is_integrated());
    }

    #[test]
    fn integrated_gpu_gets_gpu_compute_affinity_bonus() {
        // Identical specs apart from Arch: MaxFlops must treat IntegratedGpu
        // like the other GPU classes (0.6 cost multiplier), so it wins over
        // the otherwise-identical CPU device in all three selectors.
        let igpu = DeviceSpec::integrated("igpu0", 2.0, 50_000.0, 1.0);
        let cpu = DeviceSpec {
            id: "cpu0".into(),
            arch: Arch::X86_64,
            ..igpu.clone()
        };
        let mesh = DeviceMesh::new(vec![cpu, igpu]);

        let (flops, bytes) = (1e12, 1_000_000u64);
        assert_eq!(mesh.best_for(flops, bytes, Affinity::MaxFlops), Some(1));

        let source = SysfsThermalSource;
        let policy = ThermalPolicy::default();
        assert_eq!(
            mesh.best_for_thermal(flops, bytes, Affinity::MaxFlops, &source, &policy),
            Some(1)
        );
        assert_eq!(
            mesh.best_for_network(flops, bytes, Affinity::MaxFlops, 0),
            Some(1)
        );
    }
}
