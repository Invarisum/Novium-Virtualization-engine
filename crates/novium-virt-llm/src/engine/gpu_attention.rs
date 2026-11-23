//! Optional GPU-resident paged attention via the CUDA backend.
//!
//! The CPU path remains the default; when a CUDA device is available this
//! bridge uploads the gathered K/V pages and runs the device kernel.

use anyhow::{anyhow, Result};
use novium_virt_gpu::{BackendRegistry, BackendType, ComputeBackend};
use std::sync::Arc;

pub struct GpuAttentionBridge {
    backend: Arc<dyn ComputeBackend>,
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
            .map(|backend| Self { backend })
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

        let f32_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>() };
        let q_bytes = f32_bytes(q);
        let k_bytes = f32_bytes(&k_pages[..tokens * kv_dim]);
        let v_bytes = f32_bytes(&v_pages[..tokens * kv_dim]);
        let table_u32: Vec<u32> = page_table.iter().map(|&b| b as u32).collect();
        let table_bytes: Vec<u8> = table_u32.iter().flat_map(|x| x.to_le_bytes()).collect();
        let out_len = num_heads * head_dim;

        let q_buf = self.backend.alloc(q_bytes.len())?;
        let k_buf = self.backend.alloc(k_bytes.len())?;
        let v_buf = self.backend.alloc(v_bytes.len())?;
        let t_buf = self.backend.alloc(table_bytes.len())?;
        let o_buf = self.backend.alloc(out_len * 4)?;
        self.backend.copy_h2d(&q_bytes, &q_buf)?;
        self.backend.copy_h2d(&k_bytes, &k_buf)?;
        self.backend.copy_h2d(&v_bytes, &v_buf)?;
        self.backend.copy_h2d(&table_bytes, &t_buf)?;
        self.backend.paged_attention_f32(
            &q_buf,
            &k_buf,
            &v_buf,
            &t_buf,
            &o_buf,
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
