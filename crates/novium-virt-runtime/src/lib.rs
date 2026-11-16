//! Auto-slicing runtime: takes an AI workload, slices phases across the mesh.
//! Canonical policy: prefill (compute-bound) -> GPU/ASIC cluster,
//! decode/token-gen (latency-bound) -> edge NPU — app code never changes.
//!
//! Virtual accelerator: `set_virtual_accelerator(true)` routes ALL emulation
//! (every phase of every workload) through the Novium Emulator registered as a
//! virtual accelerator device (`novium-emu0`) in the mesh. Runtime switch;
//! disabling removes the device and restores the analytical model.
use anyhow::Result;
use novium_virt_core::{DeviceMesh, SlicePlan, Workload};
use novium_virt_dma::DmaEngine;
use novium_virt_kvcache::PagedKvStore;
use tracing::info;

mod emulator;
pub use emulator::{VirtualAccelerator, EMU_DEVICE_ID};

const KV_BLOCK_SIZE: usize = 256;
const KV_BLOCKS_PER_REQUEST: usize = 64;

pub struct Runtime {
    pub mesh: DeviceMesh,
    pub dma: DmaEngine,
    pub fabric_cap_mbps: f64,
    pub kv_store: PagedKvStore,
    virtual_accelerator: Option<VirtualAccelerator>,
    virtual_accelerator_on: bool,
}

impl Runtime {
    pub fn new(mesh: DeviceMesh, fabric_cap_mbps: f64) -> Self {
        let mut dma = DmaEngine::new(1024);
        dma.set_bandwidth_cap(fabric_cap_mbps);
        let kv_store = PagedKvStore::new(KV_BLOCKS_PER_REQUEST, KV_BLOCK_SIZE);
        Self {
            mesh,
            dma,
            fabric_cap_mbps,
            kv_store,
            virtual_accelerator: None,
            virtual_accelerator_on: false,
        }
    }

    /// Runtime toggle: send all emulation through the emulator acting as a
    /// virtual accelerator in the mesh. `Ok(true)` once enabled, `Ok(false)`
    /// once disabled. Enabling loads `libaism_emulator` (`NVE_EMU_LIB` or
    /// platform default) and registers `novium-emu0`; failure leaves the mesh
    /// untouched and returns the error.
    pub fn set_virtual_accelerator(&mut self, enabled: bool) -> Result<bool> {
        if enabled {
            if self.virtual_accelerator.is_none() {
                self.virtual_accelerator = Some(VirtualAccelerator::load()?);
            }
            if !self.mesh.devices.iter().any(|d| d.id == EMU_DEVICE_ID) {
                self.mesh.devices.push(VirtualAccelerator::device_spec());
            }
            self.virtual_accelerator_on = true;
            info!("virtual accelerator enabled: all phases -> {}", EMU_DEVICE_ID);
        } else {
            self.mesh.devices.retain(|d| d.id != EMU_DEVICE_ID);
            self.virtual_accelerator_on = false;
            info!("virtual accelerator disabled: analytical mesh restored");
        }
        Ok(self.virtual_accelerator_on)
    }

    /// Whether the virtual-accelerator toggle is currently on.
    pub fn virtual_accelerator_enabled(&self) -> bool {
        self.virtual_accelerator_on
    }

    fn emu_index(&self) -> Option<usize> {
        self.mesh.devices.iter().position(|d| d.id == EMU_DEVICE_ID)
    }

    /// Plan only — pure scheduling, no data movement.
    /// With the virtual-accelerator toggle on, every phase is placed on the
    /// emulator device; the analytical cost model still estimates each slice.
    pub fn plan(&self, wl: &Workload) -> Vec<SlicePlan> {
        wl.phases.iter().map(|p| {
            let idx = if self.virtual_accelerator_on {
                self.emu_index().expect("emu device registered while toggle is on")
            } else {
                self.mesh.best_for(p.flops, p.bytes, p.affinity).unwrap_or(0)
            };
            let d = &self.mesh.devices[idx];
            SlicePlan {
                phase: p.name.clone(),
                device_id: d.id.clone(),
                device_index: idx,
                expect_ms: d.cost_ms(p.flops, p.bytes),
                migrate_bytes: p.bytes,
                emu_cycles: None,
            }
        }).collect()
    }

    /// Execute the plan with KV-cache integration: prefill allocates blocks,
    /// decode appends per-layer, cross-device migration uses CoW sharing.
    /// With the virtual-accelerator toggle on, each phase is also dispatched
    /// to the emulator and the slice carries its real `emu_cycles`.
    pub async fn execute(&mut self, wl: &Workload, req_id: u64) -> Result<Vec<SlicePlan>> {
        let mut plan = self.plan(wl);
        let mut prev: Option<Vec<u8>> = None;
        for (phase_idx, s) in plan.iter_mut().enumerate() {
            let payload = prev.take().unwrap_or_else(|| vec![7u8; s.migrate_bytes.min(1 << 20) as usize]);
            let mut out = vec![0u8; payload.len()];
            let (ticket, ms) = self.dma.transfer(&payload, &mut out)?;

            // Virtual accelerator path: real emulation, real telemetry.
            if s.device_id == EMU_DEVICE_ID {
                if let Some(emu) = &self.virtual_accelerator {
                    let dsp = emu.dispatch_phase(&s.phase)?;
                    info!(phase = %s.phase, device = %s.device_id,
                          cycles = dsp.cycles, instructions = dsp.instructions,
                          dma_bytes = dsp.dma_bytes, halted = dsp.halted,
                          "phase emulated on virtual accelerator");
                    s.emu_cycles = Some(dsp.cycles);
                }
            }

            match s.phase.as_str() {
                "prefill" => {
                    let blocks = self.kv_store.allocate_blocks(req_id, phase_idx, 4)?;
                    info!(phase = %s.phase, device = %s.device_id, blocks = blocks.len(),
                          "prefill: allocated KV blocks");
                }
                "decode" => {
                    let block_idx = self.kv_store.append_block(req_id, phase_idx)?;
                    info!(phase = %s.phase, device = %s.device_id, block = block_idx,
                          "decode: appended KV block");
                }
                _ => {}
            }

            info!(phase = %s.phase, device = %s.device_id,
                  ticket, expect_ms = s.expect_ms, dma_ms = ms, emu_cycles = ?s.emu_cycles, "slice executed");
            prev = Some(out);
        }
        self.dma.poll();
        Ok(plan)
    }

    /// Peers discovered from `NVE_PEERS` / `NVE_RDMA_ENDPOINT`.
    pub fn peers(&self) -> Vec<String> {
        novium_virt_rdma::discover_endpoints()
    }

    /// NCCL-style collectives over the discovered peer group.
    pub fn cluster_all_reduce(&self, rank: usize, local: &[f32]) -> Result<Vec<f32>> {
        let peers = self.peers();
        novium_virt_rdma::collectives::all_reduce(&peers, rank, local)
    }

    pub fn cluster_all_gather(&self, rank: usize, local: &[f32]) -> Result<Vec<f32>> {
        let peers = self.peers();
        novium_virt_rdma::collectives::all_gather(&peers, rank, local)
    }

    pub fn cluster_barrier(&self, rank: usize) -> Result<()> {
        let peers = self.peers();
        novium_virt_rdma::collectives::barrier(&peers, rank)
    }

    /// Export a request's KV blocks for one layer to a remote peer over the
    /// framed TCP/RDMA transport. Returns payload bytes sent.
    pub fn export_kv(&self, endpoint: &str, req_id: u64, layer: usize) -> Result<usize> {
        let mut blocks = Vec::new();
        for pos in 0..self.kv_store.tables.get(&(req_id, layer)).map_or(0, |t| t.len()) {
            let data = self.kv_store.get_block(req_id, layer, pos)
                .map(|b| b.data.clone())
                .unwrap_or_default();
            blocks.push((req_id, layer * 1_000_000 + pos, data));
        }
        let transport = novium_virt_rdma::rdma_transport()?;
        transport.transfer_blocks("local", endpoint, &blocks)
    }

    /// Broadcast one layer's KV state to all discovered peers.
    pub fn export_kv_to_peers(&self, req_id: u64, layer: usize) -> Result<usize> {
        let mut total = 0;
        for peer in self.peers() {
            total += self.export_kv(&peer, req_id, layer)?;
        }
        Ok(total)
    }

    /// Migrate KV-cache between devices: share blocks (zero-copy) when
    /// possible, CoW only when the destination needs to diverge.
    pub fn migrate_kv(&mut self, src_req: u64, dst_req: u64, layer: usize) -> Result<usize> {
        let mut migrated = 0usize;
        let table = self.kv_store.tables.get(&(src_req, layer)).cloned();
        if let Some(t) = table {
            for pos in 0..t.len() {
                self.kv_store.share_block(src_req, layer, pos, dst_req, layer)?;
                migrated += 1;
            }
        }
        Ok(migrated)
    }
}
