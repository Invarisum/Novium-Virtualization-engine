//! Compressed KV-cache store: wraps PagedKvStore with transparent compression.

use crate::formats::*;
use anyhow::Result;
use novium_virt_kvcache::PagedKvStore;
use std::collections::HashMap;

pub struct CompressedKvStore {
    inner: PagedKvStore,
    format: CompressionFormat,
    scales: HashMap<(u64, usize, usize), f32>,
}

impl CompressedKvStore {
    pub fn new(num_blocks: usize, block_size: usize, format: CompressionFormat) -> Self {
        let inner_block_size = (block_size as f32 / format.ratio()) as usize;
        Self {
            inner: PagedKvStore::new(num_blocks, inner_block_size.max(64)),
            format,
            scales: HashMap::new(),
        }
    }

    pub fn format(&self) -> CompressionFormat {
        self.format
    }

    pub fn write(&mut self, req_id: u64, layer: usize, pos: usize, data: &[f32]) -> Result<()> {
        let compressed = match self.format {
            CompressionFormat::None => data.iter().flat_map(|&f| f.to_le_bytes()).collect(),
            CompressionFormat::Fp16 => compress_fp32_to_fp16(data),
            CompressionFormat::Fp8E4M3 => compress_fp32_to_fp8_e4m3(data),
            CompressionFormat::Fp8E5M2 => compress_fp32_to_fp8_e5m2(data),
            CompressionFormat::Int8 => {
                let (packed, scale) = compress_fp32_to_int8(data);
                self.scales.insert((req_id, layer, pos), scale);
                packed
            }
            CompressionFormat::Int4 => {
                let (packed, scale) = compress_fp32_to_int4(data);
                self.scales.insert((req_id, layer, pos), scale);
                packed
            }
            CompressionFormat::Nvfp4 => {
                let (packed, scale) = compress_fp32_to_nvfp4(data);
                self.scales.insert((req_id, layer, pos), scale);
                packed
            }
        };
        let block_idx = pos / (self.inner.block_size() / 4);
        if let Some(block) = self.inner.get_block_mut(req_id, layer, block_idx) {
            let end = compressed.len().min(block.data.len());
            block.data[..end].copy_from_slice(&compressed[..end]);
        }
        Ok(())
    }

    pub fn read(&self, req_id: u64, layer: usize, pos: usize) -> Result<Vec<f32>> {
        let block_idx = pos / (self.inner.block_size() / 4);
        let block = self
            .inner
            .get_block(req_id, layer, block_idx)
            .ok_or_else(|| anyhow::anyhow!("block not found"))?;
        let scale = self
            .scales
            .get(&(req_id, layer, pos))
            .copied()
            .unwrap_or(1.0);
        let data = match self.format {
            CompressionFormat::None => block
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            CompressionFormat::Fp16 => decompress_fp16_to_fp32(&block.data),
            CompressionFormat::Fp8E4M3 => decompress_fp8_e4m3_to_fp32(&block.data),
            CompressionFormat::Fp8E5M2 => decompress_fp8_e5m2_to_fp32(&block.data),
            CompressionFormat::Int8 => decompress_int8_to_fp32(&block.data, scale),
            CompressionFormat::Int4 => decompress_int4_to_fp32(&block.data, scale),
            CompressionFormat::Nvfp4 => decompress_nvfp4_to_fp32(&block.data, scale),
        };
        Ok(data)
    }

    pub fn compression_ratio(&self) -> f32 {
        self.format.ratio()
    }

    pub fn inner(&self) -> &PagedKvStore {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut PagedKvStore {
        &mut self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compressed_store_fp8() {
        let mut store = CompressedKvStore::new(16, 256, CompressionFormat::Fp8E4M3);
        let data = vec![1.0f32, -0.5, 0.25, 100.0];
        store.inner_mut().allocate_blocks(1, 0, 1).unwrap();
        store.write(1, 0, 0, &data).unwrap();
        let recovered = store.read(1, 0, 0).unwrap();
        assert!(recovered.len() >= data.len());
    }

    #[test]
    fn test_compressed_store_int4() {
        let mut store = CompressedKvStore::new(16, 256, CompressionFormat::Int4);
        let data = vec![1.0f32, -0.5, 0.25, 100.0];
        store.inner_mut().allocate_blocks(1, 0, 1).unwrap();
        store.write(1, 0, 0, &data).unwrap();
        let recovered = store.read(1, 0, 0).unwrap();
        assert!(recovered.len() >= data.len());
    }

    #[test]
    fn test_compression_ratio() {
        let store = CompressedKvStore::new(16, 256, CompressionFormat::Int4);
        assert_eq!(store.compression_ratio(), 8.0);
    }
}
