//! Optional GPU-resident paged attention via the CUDA backend.
//!
//! The CPU path remains the default; when a CUDA device is available this
//! bridge uploads the gathered K/V pages and runs the device kernel.

use anyhow::{anyhow, Result};
use novium_virt_gpu::{BackendRegistry, BackendType, ComputeBackend, DmaBuf};
use std::sync::{Arc, Mutex};

/// Reusable device buffers. The fused GPU engine never allocates per token;
/// this bridge previously allocated 5 buffers and did 5 copies on every one
/// of the 28 attention calls per token — the dominant cost of the combined
/// CPU+GPU path. Keeping one buffer per role removes that entirely.
#[derive(Default)]
struct AttnScratch {
    q: Option<DmaBuf>,
    k: Option<DmaBuf>,
    v: Option<DmaBuf>,
    table: Option<DmaBuf>,
    out: Option<DmaBuf>,
}

impl AttnScratch {
    fn ensure(slot: &mut Option<DmaBuf>, backend: &dyn ComputeBackend, bytes: usize) -> Result<()> {
        let needs_new = slot.as_ref().map(|b| b.len() < bytes).unwrap_or(true);
        if needs_new {
            *slot = Some(backend.alloc(bytes)?);
        }
        Ok(())
    }
}

pub struct GpuAttentionBridge {
    backend: Arc<dyn ComputeBackend>,
    scratch: Mutex<AttnScratch>,
}

/// Reinterpret an f32 slice as its LE bytes without allocating or copying.
/// Safe: f32 has no padding or invalid bit patterns for a byte read.
fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

impl GpuAttentionBridge {
    /// Select the CUDA backend through the registry. Other backends can be
    /// plugged in via `with_backend`; their `paged_attention_f32` returns `Err`
    /// and the caller falls back to host attention.
    pub fn try_new() -> Option<Self> {
        Self::with_backend(BackendType::Cuda)
    }

    pub fn with_backend(kind: BackendType) -> Option<Self> {
        BackendRegistry::new()
            .get(kind)
            .map(|backend| Self { backend, scratch: Mutex::new(AttnScratch::default()) })
    }

    pub fn device_name(&self) -> &str {
        self.backend.device_name()
    }

    /// Run paged attention on the GPU and return `[num_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        q: &[f32],
        k_pages: &[f32],
        v_pages: &[f32],
        page_table: &[usize],
        tokens_per_block: usize,
        kv_dim: usize,
        head_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let tokens = pos + 1;
        if kv_dim == 0
            || head_dim == 0
            || num_heads == 0
            || num_kv_heads == 0
            || tokens_per_block == 0
        {
            return Err(anyhow!("invalid attention dimensions"));
        }
        if k_pages.len() < tokens * kv_dim || v_pages.len() < tokens * kv_dim {
            return Err(anyhow!("short KV pages"));
        }
        if q.len() < num_heads * head_dim {
            return Err(anyhow!("short query"));
        }

        let table_u32: Vec<u32> = page_table.iter().map(|&b| b as u32).collect();
        let out_len = num_heads * head_dim;
        let kslice = &k_pages[..tokens * kv_dim];
        let vslice = &v_pages[..tokens * kv_dim];

        let mut scratch = self.scratch.lock().unwrap();
        AttnScratch::ensure(&mut scratch.q, &*self.backend, q.len() * 4)?;
        AttnScratch::ensure(&mut scratch.k, &*self.backend, kslice.len() * 4)?;
        AttnScratch::ensure(&mut scratch.v, &*self.backend, vslice.len() * 4)?;
        AttnScratch::ensure(&mut scratch.table, &*self.backend, table_u32.len() * 4)?;
        AttnScratch::ensure(&mut scratch.out, &*self.backend, out_len * 4)?;
        let (q_buf, k_buf, v_buf, t_buf, o_buf) = (
            scratch.q.as_ref().unwrap(),
            scratch.k.as_ref().unwrap(),
            scratch.v.as_ref().unwrap(),
            scratch.table.as_ref().unwrap(),
            scratch.out.as_ref().unwrap(),
        );
        self.backend.copy_h2d(as_bytes(q), q_buf)?;
        self.backend.copy_h2d(as_bytes(kslice), k_buf)?;
        self.backend.copy_h2d(as_bytes(vslice), v_buf)?;
        self.backend.copy_h2d(
            unsafe {
                std::slice::from_raw_parts(
                    table_u32.as_ptr() as *const u8,
                    table_u32.len() * 4,
                )
            },
            t_buf,
        )?;
        self.backend.paged_attention_f32(
            q_buf,
            k_buf,
            v_buf,
            t_buf,
            o_buf,
            tokens_per_block,
            kv_dim,
            head_dim,
            num_heads,
            num_kv_heads,
            pos,
        )?;
        let mut out_bytes = vec![0u8; out_len * 4];
        self.backend.copy_d2h(&o_buf, &mut out_bytes)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}
