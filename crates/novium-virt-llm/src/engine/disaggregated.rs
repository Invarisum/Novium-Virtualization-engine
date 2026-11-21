//! Real prefill/decode (PD) disaggregation across devices.
//!
//! Prefill is a compute-bound, highly parallel job; decode is a latency-bound,
//! memory-bandwidth-bound job. Running them on different devices is therefore
//! profitable, but it requires moving the KV cache between them. This module
//! implements exactly that split:
//!
//! 1. [`DisaggregatedEngine::prefill_and_export`] runs a full prompt through the
//!    **prefill** engine and streams every filled KV block to the decode side
//!    over framed TCP (`novium_virt_rdma::send_kv_block`).
//! 2. [`DisaggregatedEngine::start_kv_receiver`] mounts a receiver on the decode
//!    side that calls [`DisaggregatedEngine::import_kv_block`] for every frame.
//! 3. [`DisaggregatedEngine::decode_step`] then continues generation on the
//!    **decode** engine using the imported KV state.
//!
//! Each block is keyed as `layer * 1_000_000 + token_pos`, so a receiver can
//! recover both coordinates from a single `u64` and import blocks in any order.
//! A single-host, network-free path ([`DisaggregatedEngine::local_transfer`])
//! is also provided for tests and co-located PD splits.

use super::InferenceEngine;
use crate::engine::KV_TOKENS_PER_BLOCK;
use anyhow::{bail, Result};
use novium_virt_kvcache::PagedKvStore;
use novium_virt_rdma::{send_kv_block, serve_tcp};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

/// Number of decimal digits reserved for the token position inside a KV block
/// key. Keys are `layer * 1_000_000 + token_pos`.
const LAYER_KEY_STRIDE: usize = 1_000_000;

/// Byte length of the RDMA/TCP KV frame header: three little-endian `u64`s
/// `(req_id, block_key, payload_len)`.
const KV_FRAME_HEADER_LEN: usize = 24;

/// Describes the two devices taking part in a PD split and where the decode
/// side listens for KV blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisaggregationConfig {
    /// Human-readable identity of the device that runs prefill.
    pub prefill_device: String,
    /// Human-readable identity of the device that runs decode.
    pub decode_device: String,
    /// `host:port` of the decode-side KV receiver.
    pub decode_endpoint: String,
    /// Expected KV block size in bytes. `0` means "defer to each engine's
    /// `kv_store.block_size()`" (the block is copied verbatim either way).
    pub kv_block_bytes: usize,
}

impl Default for DisaggregationConfig {
    fn default() -> Self {
        Self {
            prefill_device: "prefill:0".to_string(),
            decode_device: "decode:0".to_string(),
            decode_endpoint: "127.0.0.1:9999".to_string(),
            kv_block_bytes: 0,
        }
    }
}

/// A prefill engine, a decode engine, and the link between them.
///
/// # Ownership change
///
/// The decode engine is held in an `Arc<Mutex<..>>` rather than by value. The
/// TCP receiver handler handed to `serve_tcp` must be `Send + Sync + 'static`,
/// so it cannot borrow `&mut self` from this struct. Sharing the decode engine
/// behind a mutex lets both the receiver thread and the caller mutate the same
/// instance; [`DisaggregatedEngine::decode_mut`] provides the guard-based
/// accessor. `InferenceEngine` is `Send` (its only interior-mutability member
/// is a `RefCell`, which is `Send`), so `Arc<Mutex<_>>` is `Send + Sync`.
pub struct DisaggregatedEngine {
    /// Prefill engine. Owned directly because it is only touched from the
    /// calling thread.
    pub prefill: InferenceEngine,
    /// Decode engine, shared with the KV receiver thread (see above).
    pub decode: Arc<Mutex<InferenceEngine>>,
    /// Disaggregation settings.
    pub config: DisaggregationConfig,
}

impl DisaggregatedEngine {
    /// Pair a prefill engine with a decode engine.
    pub fn new(
        prefill: InferenceEngine,
        decode: InferenceEngine,
        config: DisaggregationConfig,
    ) -> Self {
        Self {
            prefill,
            decode: Arc::new(Mutex::new(decode)),
            config,
        }
    }

    /// Lock the shared decode engine. Prefer this over touching `decode`
    /// directly so both local calls and the network receiver serialize on the
    /// same mutex.
    pub fn decode_mut(&self) -> MutexGuard<'_, InferenceEngine> {
        self.decode.lock().expect("decode mutex poisoned")
    }

    /// Run the prompt through the prefill engine, then stream every KV block it
    /// produced to the decode endpoint. Returns the final-token hidden state so
    /// the caller can sample the first decode token locally if desired.
    pub fn prefill_and_export(&mut self, tokens: &[u32], req_id: u64) -> Result<Vec<f32>> {
        let hidden = self.prefill.prefill_chunk(tokens, 0, req_id)?;
        let num_layers = self.prefill.model.config().num_layers;

        for layer in 0..num_layers {
            let nblocks = self
                .prefill
                .kv_store
                .tables
                .get(&(req_id, layer))
                .map_or(0, |table| table.len());
            for block_pos in 0..nblocks {
                let data = match self.prefill.kv_store.get_block(req_id, layer, block_pos) {
                    Some(block) => block.data.clone(),
                    None => continue,
                };
                let token_pos = block_pos * KV_TOKENS_PER_BLOCK;
                let key = layer * LAYER_KEY_STRIDE + token_pos;
                send_kv_block(&self.config.decode_endpoint, req_id, key, &data)?;
            }
        }
        Ok(hidden)
    }

    /// Import one KV block into the decode engine.
    ///
    /// `pos` is a token position; the containing block is `pos / 8`. Blocks may
    /// arrive in any order: missing earlier blocks are allocated on demand so a
    /// later block never has to wait for its predecessors.
    pub fn import_kv_block(
        &mut self,
        req_id: u64,
        layer: usize,
        pos: usize,
        data: &[u8],
    ) -> Result<()> {
        let mut decode = self.decode_mut();
        Self::import_into(&mut decode, req_id, layer, pos, data)
    }

    /// Shared import routine used by both the public importer and the network
    /// receiver. Keeping it as an associated function avoids needing `&mut
    /// self` in the `serve_tcp` handler.
    fn import_into(
        decode: &mut InferenceEngine,
        req_id: u64,
        layer: usize,
        pos: usize,
        data: &[u8],
    ) -> Result<()> {
        copy_kv_block(
            &mut decode.kv_store,
            req_id,
            layer,
            pos / KV_TOKENS_PER_BLOCK,
            data,
        )?;
        Ok(())
    }

    /// Start a framed TCP server on `127.0.0.1:0` that imports KV blocks into
    /// the decode engine. Returns the chosen port and the accept-loop thread
    /// handle. Block keys are split back into
    /// `layer = key / 1_000_000`, `pos = key % 1_000_000`.
    pub fn start_kv_receiver(&self) -> Result<(u16, JoinHandle<()>)> {
        let decode = Arc::clone(&self.decode);
        serve_tcp("127.0.0.1:0", move |frame: Vec<u8>| -> Result<Vec<u8>> {
            let (req_id, key, data) = parse_kv_frame(&frame)?;
            let layer = key / LAYER_KEY_STRIDE;
            let pos = key % LAYER_KEY_STRIDE;
            let mut engine = decode.lock().expect("decode mutex poisoned");
            Self::import_into(&mut engine, req_id, layer, pos, data)?;
            Ok(Vec::new())
        })
    }

    /// Decode one token on the decode engine using its own sampling params,
    /// then return the sampled next token.
    pub fn decode_step(&self, token: u32, pos: usize, req_id: u64) -> Result<u32> {
        let mut decode = self.decode_mut();
        let hidden = decode.forward_transformer(token, pos, req_id)?;
        let mut logits = decode.logits(&hidden);
        crate::graph::softmax(&mut logits);
        let params = decode.params.clone();
        let next = crate::sampling::sample(&logits, &params, &mut decode.rng, &[]) as u32;
        Ok(next)
    }

    /// Copy all of a request's KV blocks from the prefill store to the decode
    /// store in-process (no network). Returns the number of payload bytes
    /// copied. Useful for tests and single-host PD splits.
    pub fn local_transfer(&mut self, req_id: u64) -> Result<usize> {
        let mut decode = self.decode_mut();
        copy_store_blocks(&self.prefill.kv_store, &mut decode.kv_store, req_id)
    }
}

/// Ensure `dst` has a block at logical index `block_pos` for `(req_id, layer)`
/// and copy `data` into it, growing the table if the block arrived early.
/// Returns the number of bytes actually written.
fn copy_kv_block(
    dst: &mut PagedKvStore,
    req_id: u64,
    layer: usize,
    block_pos: usize,
    data: &[u8],
) -> Result<usize> {
    let have = dst
        .tables
        .get(&(req_id, layer))
        .map_or(0, |table| table.len());
    if have <= block_pos {
        dst.allocate_blocks(req_id, layer, block_pos + 1 - have)?;
    }
    let block = dst.get_block_mut(req_id, layer, block_pos).ok_or_else(|| {
        anyhow::anyhow!(
            "missing decode KV block for req {} layer {} block {}",
            req_id,
            layer,
            block_pos
        )
    })?;
    let n = data.len().min(block.data.len());
    block.data[..n].copy_from_slice(&data[..n]);
    Ok(n)
}

/// Copy every KV block belonging to `req_id` from `src` to `dst`, preserving
/// layer and logical block order. Pure helper — no model or network required.
fn copy_store_blocks(src: &PagedKvStore, dst: &mut PagedKvStore, req_id: u64) -> Result<usize> {
    let layers: Vec<usize> = src
        .tables
        .iter()
        .filter(|((owner, _), _)| *owner == req_id)
        .map(|((_, layer), _)| *layer)
        .collect();

    let mut copied = 0usize;
    for layer in layers {
        let nblocks = src
            .tables
            .get(&(req_id, layer))
            .map_or(0, |table| table.len());
        for block_pos in 0..nblocks {
            let data = match src.get_block(req_id, layer, block_pos) {
                Some(block) => block.data.clone(),
                None => continue,
            };
            copied += copy_kv_block(dst, req_id, layer, block_pos, &data)?;
        }
    }
    Ok(copied)
}

/// Parse a framed KV block emitted by `send_kv_block`:
/// `[req_id:u64][block_key:u64][len:u64][data...]`.
fn parse_kv_frame(frame: &[u8]) -> Result<(u64, usize, &[u8])> {
    if frame.len() < KV_FRAME_HEADER_LEN {
        bail!("KV frame too short: {} bytes", frame.len());
    }
    let req_id = u64::from_le_bytes(frame[0..8].try_into()?);
    let key = u64::from_le_bytes(frame[8..16].try_into()?) as usize;
    let len = u64::from_le_bytes(frame[16..24].try_into()?) as usize;
    let data = &frame[KV_FRAME_HEADER_LEN..];
    if data.len() != len {
        bail!(
            "KV frame length mismatch: header says {} bytes, got {}",
            len,
            data.len()
        );
    }
    Ok((req_id, key, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(req: u64, layers: usize, blocks_each: usize, block_bytes: usize) -> PagedKvStore {
        let mut s = PagedKvStore::new(64, block_bytes);
        for layer in 0..layers {
            s.allocate_blocks(req, layer, blocks_each).unwrap();
        }
        s
    }

    /// `local_transfer`'s core helper copies a single filled block byte-for-byte
    /// into a decode store that has no tables yet.
    #[test]
    fn local_transfer_copies_single_block() {
        let (req, bytes) = (7u64, 64usize);
        let mut src = store(req, 1, 1, bytes);
        let mut dst = store(req, 1, 0, bytes);

        let pattern: Vec<u8> = (0..bytes)
            .map(|i| (i as u8).wrapping_mul(3).wrapping_add(1))
            .collect();
        src.get_block_mut(req, 0, 0)
            .unwrap()
            .data
            .copy_from_slice(&pattern);

        let copied = copy_store_blocks(&src, &mut dst, req).unwrap();
        assert_eq!(copied, bytes);
        assert_eq!(dst.tables.get(&(req, 0)).unwrap().len(), 1);
        assert_eq!(dst.get_block(req, 0, 0).unwrap().data, pattern);
    }

    /// All layers and blocks are copied, and blocks imported out of order grow
    /// the decode table so no earlier block needs to arrive first.
    #[test]
    fn local_transfer_copies_all_layers_and_handles_out_of_order_import() {
        let (req, bytes, layers, blocks) = (11u64, 128usize, 2usize, 3usize);
        let mut src = store(req, layers, blocks, bytes);
        for layer in 0..layers {
            for block_pos in 0..blocks {
                let block = src.get_block_mut(req, layer, block_pos).unwrap();
                for (i, byte) in block.data.iter_mut().enumerate() {
                    *byte = (layer * 40 + block_pos * 10 + i % 7) as u8;
                }
            }
        }

        let mut dst = store(req, layers, 0, bytes);
        let copied = copy_store_blocks(&src, &mut dst, req).unwrap();
        assert_eq!(copied, layers * blocks * bytes);
        for layer in 0..layers {
            assert_eq!(dst.tables.get(&(req, layer)).unwrap().len(), blocks);
            for block_pos in 0..blocks {
                assert_eq!(
                    dst.get_block(req, layer, block_pos).unwrap().data,
                    src.get_block(req, layer, block_pos).unwrap().data
                );
            }
        }

        // Import block 2 into an empty store before blocks 0 and 1.
        let mut ooo = store(req, 1, 0, bytes);
        let block_two = dst.get_block(req, 0, 2).unwrap().data.clone();
        let written = copy_kv_block(&mut ooo, req, 0, 2, &block_two).unwrap();
        assert_eq!(written, bytes);
        assert_eq!(ooo.tables.get(&(req, 0)).unwrap().len(), 3);
        assert_eq!(ooo.get_block(req, 0, 2).unwrap().data, block_two);
    }

    /// The wire header round-trips through the receiver's parser, including the
    /// `layer * 1_000_000 + pos` key packing.
    #[test]
    fn parse_kv_frame_recovers_layer_and_pos() {
        let (req, layer, pos) = (99u64, 4usize, 17usize);
        let payload = b"kv-data";
        let key = layer * LAYER_KEY_STRIDE + pos;
        let mut frame = Vec::new();
        frame.extend_from_slice(&req.to_le_bytes());
        frame.extend_from_slice(&(key as u64).to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        frame.extend_from_slice(payload);

        let (got_req, got_key, got_data) = parse_kv_frame(&frame).unwrap();
        assert_eq!(got_req, req);
        assert_eq!(got_key / LAYER_KEY_STRIDE, layer);
        assert_eq!(got_key % LAYER_KEY_STRIDE, pos);
        assert_eq!(got_data, &payload[..]);

        assert!(parse_kv_frame(&frame[..10]).is_err());
    }
}
