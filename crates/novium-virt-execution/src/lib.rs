//! Vendor-agnostic distributed execution engine.
//! Partitions model layers across heterogeneous targets (GPU, NPU, CPU)
//! and routes KV-cache migrations transparently.

use anyhow::Result;
use novium_virt_core::{Affinity, Arch, DeviceSpec};
use serde::{Deserialize, Serialize};

pub mod cluster;
pub mod tensor_parallel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSpec {
    pub name: String,
    pub flops: f64,
    pub weights_bytes: u64,
    pub activation_bytes: u64,
    pub is_attention: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelGraph {
    pub name: String,
    pub layers: Vec<LayerSpec>,
    pub num_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
}

impl ModelGraph {
    pub fn new(name: impl Into<String>, layers: Vec<LayerSpec>) -> Self {
        Self {
            name: name.into(),
            layers,
            num_heads: 32,
            head_dim: 128,
            max_seq_len: 4096,
        }
    }

    pub fn total_flops(&self) -> f64 {
        self.layers.iter().map(|l| l.flops).sum()
    }

    pub fn total_weights(&self) -> u64 {
        self.layers.iter().map(|l| l.weights_bytes).sum()
    }
}

#[derive(Debug, Clone)]
pub struct PartitionPlan {
    pub layer_name: String,
    pub device_index: usize,
    pub device_id: String,
    pub is_prefill: bool,
    pub expect_ms: f64,
}

#[derive(Debug)]
pub struct ExecutionEngine {
    pub devices: Vec<DeviceSpec>,
    pub kv_blocks_per_layer: usize,
    pub kv_block_size: usize,
}

#[derive(Debug, Clone)]
pub struct PipelineStage {
    pub name: String,
    pub device_index: usize,
    pub layers: Vec<usize>,
    pub start_layer: usize,
    pub end_layer: usize,
    pub device_id: String,
}

#[derive(Debug, Clone)]
pub struct DeviceLoadInfo {
    /// Device index
    pub device_index: usize,
    /// Expected execution time in ms
    pub expected_ms: f64,
    /// Whether device is on same network as current request
    pub same_network: bool,
    /// Current load factor
    pub load_factor: f64,
}

impl ExecutionEngine {
    pub fn new(devices: Vec<DeviceSpec>) -> Self {
        Self {
            devices,
            kv_blocks_per_layer: 8,
            kv_block_size: 256,
        }
    }

    /// Create a pipeline plan that splits model layers across devices.
    /// Uses round-robin layer distribution to balance work across stages.
    pub fn pipeline_plan(&self, model: &ModelGraph) -> Result<Vec<PipelineStage>> {
        let num_stages = self.devices.len().max(1);
        let total_layers = model.layers.len();
        let layers_per_stage = (total_layers + num_stages - 1) / num_stages;

        let mut stages = Vec::new();
        for stage_idx in 0..num_stages {
            let start_layer = stage_idx * layers_per_stage;
            let end_layer = std::cmp::min(start_layer + layers_per_stage, total_layers);
            if start_layer >= total_layers {
                break;
            }
            let layers: Vec<usize> = (start_layer..end_layer).collect();
            let device_idx = stage_idx % self.devices.len();
            let d = &self.devices[device_idx];
            stages.push(PipelineStage {
                name: format!("stage-{}", stage_idx),
                device_index: device_idx,
                layers,
                start_layer,
                end_layer,
                device_id: d.id.clone(),
            });
        }
        Ok(stages)
    }

    pub fn partition(&self, model: &ModelGraph) -> Result<Vec<PartitionPlan>> {
        let mut plans = Vec::new();
        for layer in &model.layers {
            let affinity = if layer.is_attention {
                Affinity::MaxFlops
            } else {
                Affinity::MinLatency
            };
            let idx = self
                .devices
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let score = |d: &DeviceSpec| -> f64 {
                        let compute = layer.flops / (d.tflops * 1e12) * 1e3;
                        let mem = layer.weights_bytes as f64 / (d.mem_bw_mbps * 1e6) * 1e3;
                        let lat = d.latency_us / 1e3;
                        match affinity {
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
                            _ => compute.max(mem) + lat,
                        }
                    };
                    score(a).partial_cmp(&score(b)).unwrap()
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let d = &self.devices[idx];
            plans.push(PartitionPlan {
                layer_name: layer.name.clone(),
                device_index: idx,
                device_id: d.id.clone(),
                is_prefill: layer.is_attention,
                expect_ms: d.cost_ms(layer.flops, layer.weights_bytes),
            });
        }
        Ok(plans)
    }

    /// Select the best device for a layer considering load balancing and
    /// network proximity. Prefers idle devices on the same network/connection.
    pub fn select_device_for_layer(
        &self,
        layer_flops: f64,
        layer_bytes: u64,
        request_network_group: usize,
    ) -> DeviceLoadInfo {
        let mut best_idx = 0;
        let mut best_score = f64::MAX;

        for (i, d) in self.devices.iter().enumerate() {
            let cost = d.cost_ms_networked(layer_flops, layer_bytes, request_network_group, 0.1);
            let same_network =
                d.network_group == request_network_group && d.supports_same_network_comm;
            let adjusted = if same_network { cost * 0.5 } else { cost * 1.5 };
            let final_score = adjusted * (1.0 + d.load_factor * 2.0);
            if final_score < best_score {
                best_score = final_score;
                best_idx = i;
            }
        }

        let d = &self.devices[best_idx];
        DeviceLoadInfo {
            device_index: best_idx,
            expected_ms: d.cost_ms_networked(layer_flops, layer_bytes, request_network_group, 0.1),
            same_network: d.network_group == request_network_group && d.supports_same_network_comm,
            load_factor: d.load_factor,
        }
    }

    /// Partition with network-aware load sharing: devices under one
    /// network/connection share layers, keeping same-network hops fast.
    pub fn partition_shared_load(
        &self,
        model: &ModelGraph,
        request_network_group: usize,
    ) -> Result<Vec<PartitionPlan>> {
        let mut plans = Vec::new();
        for layer in &model.layers {
            let info = self.select_device_for_layer(
                layer.flops,
                layer.weights_bytes,
                request_network_group,
            );
            let d = &self.devices[info.device_index];
            plans.push(PartitionPlan {
                layer_name: layer.name.clone(),
                device_index: info.device_index,
                device_id: d.id.clone(),
                is_prefill: layer.is_attention,
                expect_ms: info.expected_ms,
            });
        }
        Ok(plans)
    }

    pub fn kv_bytes_per_layer(&self) -> usize {
        self.kv_blocks_per_layer * self.kv_block_size
    }

    pub fn migration_cost_ms(&self, src: usize, dst: usize, bytes: usize) -> f64 {
        let s = &self.devices[src];
        let d = &self.devices[dst];
        // Same network/connection: lower RTT, higher effective bandwidth.
        let same_network = s.network_group == d.network_group
            && s.supports_same_network_comm
            && d.supports_same_network_comm;
        let rtt = if same_network {
            (s.latency_us + d.latency_us) / 1e3 * 0.4
        } else {
            (s.latency_us + d.latency_us) / 1e3
        };
        let bw = s.mem_bw_mbps.min(d.mem_bw_mbps) * if same_network { 1.6 } else { 1.0 };
        let transfer = bytes as f64 / (bw * 1e6) * 1e3;
        rtt + transfer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use novium_virt_core::DeviceSpec;

    fn test_devices() -> Vec<DeviceSpec> {
        vec![
            DeviceSpec {
                id: "gpu-0".into(),
                arch: Arch::CudaGpu,
                tflops: 312.0,
                vram_mb: 81920,
                mem_bw_mbps: 2039.0,
                latency_us: 2.0,
                numa_node: 0,
                pcie_addr: Some("0000:01:00.0".into()),
                network_group: 0,
                load_factor: 0.0,
                supports_same_network_comm: true,
            },
            DeviceSpec {
                id: "npu-0".into(),
                arch: Arch::EdgeNpu,
                tflops: 45.0,
                vram_mb: 16384,
                mem_bw_mbps: 200.0,
                latency_us: 0.5,
                numa_node: 0,
                pcie_addr: Some("0000:02:00.0".into()),
                network_group: 0,
                load_factor: 0.0,
                supports_same_network_comm: true,
            },
        ]
    }

    #[test]
    fn test_partition_routes_attention_to_gpu() {
        let model = ModelGraph::new(
            "llm-7b",
            vec![
                LayerSpec {
                    name: "attn-0".into(),
                    flops: 1e12,
                    weights_bytes: 1000,
                    activation_bytes: 500,
                    is_attention: true,
                },
                LayerSpec {
                    name: "ffn-0".into(),
                    flops: 1e9,
                    weights_bytes: 2000,
                    activation_bytes: 1000,
                    is_attention: false,
                },
            ],
        );
        let engine = ExecutionEngine::new(test_devices());
        let plan = engine.partition(&model).unwrap();
        assert_eq!(plan[0].device_index, 0);
        assert!(plan[0].is_prefill);
        assert_eq!(plan[1].device_index, 1);
        assert!(!plan[1].is_prefill);
    }

    #[test]
    fn test_migration_cost() {
        let engine = ExecutionEngine::new(test_devices());
        let cost = engine.migration_cost_ms(0, 1, 2048);
        assert!(cost > 0.0);
    }

    #[test]
    fn test_kv_bytes_per_layer() {
        let engine = ExecutionEngine::new(test_devices());
        assert_eq!(engine.kv_bytes_per_layer(), 2048);
    }

    #[test]
    fn test_shared_load_prefers_same_network() {
        let mut devices = test_devices();
        devices[1].network_group = 1;
        let engine = ExecutionEngine::new(devices);
        let info = engine.select_device_for_layer(1e12, 1000, 0);
        assert!(info.same_network);
        assert_eq!(info.device_index, 0);
    }
}
