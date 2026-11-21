//! Wire-format helpers for publishing and subscribing to shared contexts.
//!
//! `novium_virt_rdma::send_kv_block` / `recv_kv_block` carry exactly three
//! little-endian `u64` header words — `(req_id, layer, len)` — followed by the
//! block's raw bytes. The fabric only gets one numeric slot (`layer`) to
//! describe *where* a block belongs, so it packs both the layer index and the
//! within-layer block position into that slot:
//!
//! ```text
//! tag = layer * LAYER_TAG_STRIDE + position
//! layer = tag / LAYER_TAG_STRIDE
//! position = tag % LAYER_TAG_STRIDE
//! ```
//!
//! `LAYER_TAG_STRIDE` is 1_000_000, so a single context may hold up to one
//! million blocks per layer before tags overlap. This keeps the RDMA wire
//! format untouched while making every published block self-describing.

use anyhow::{anyhow, Result};

/// Number of block positions reserved per layer inside a wire tag.
pub const LAYER_TAG_STRIDE: usize = 1_000_000;

/// Header length of an RDMA KV-block frame: three little-endian `u64`s.
pub const KV_HEADER_LEN: usize = 24;

/// Pack `(layer, position)` into the single numeric tag used on the wire.
#[inline]
pub fn encode_block_tag(layer: usize, pos: usize) -> usize {
    layer * LAYER_TAG_STRIDE + pos
}

/// Unpack a wire tag into `(layer, position)`.
#[inline]
pub fn decode_block_tag(tag: usize) -> Result<(usize, usize)> {
    if tag >= usize::MAX - LAYER_TAG_STRIDE {
        return Err(anyhow!("block tag {} overflows", tag));
    }
    Ok((tag / LAYER_TAG_STRIDE, tag % LAYER_TAG_STRIDE))
}

/// Build the exact frame that `novium_virt_rdma::send_kv_block` puts inside its
/// length-prefixed TCP envelope. Exposed for tests and for peers implementing
/// the protocol in another language.
pub fn encode_kv_frame(req_id: u64, tag: usize, data: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(KV_HEADER_LEN + data.len());
    frame.extend_from_slice(&req_id.to_le_bytes());
    frame.extend_from_slice(&(tag as u64).to_le_bytes());
    frame.extend_from_slice(&(data.len() as u64).to_le_bytes());
    frame.extend_from_slice(data);
    frame
}

/// Parse a frame produced by [`encode_kv_frame`] (or by the RDMA crate).
pub fn decode_kv_frame(frame: &[u8]) -> Result<(u64, usize, Vec<u8>)> {
    if frame.len() < KV_HEADER_LEN {
        return Err(anyhow!("KV frame too short: {} bytes", frame.len()));
    }
    let req_id = u64::from_le_bytes(frame[0..8].try_into()?);
    let tag = u64::from_le_bytes(frame[8..16].try_into()?) as usize;
    let len = u64::from_le_bytes(frame[16..24].try_into()?) as usize;
    let data = &frame[KV_HEADER_LEN..];
    if data.len() != len {
        return Err(anyhow!(
            "KV frame length mismatch: header says {}, body has {}",
            len,
            data.len()
        ));
    }
    Ok((req_id, tag, data.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_roundtrip() {
        for &(layer, pos) in &[(0usize, 0usize), (1, 7), (42, 999_999), (3, 12)] {
            assert_eq!(
                decode_block_tag(encode_block_tag(layer, pos)).unwrap(),
                (layer, pos)
            );
        }
    }

    #[test]
    fn frame_roundtrip() {
        let data: Vec<u8> = (0..300u16).map(|i| (i % 251) as u8).collect();
        let frame = encode_kv_frame(77, encode_block_tag(2, 9), &data);
        let (req, tag, got) = decode_kv_frame(&frame).unwrap();
        assert_eq!(req, 77);
        assert_eq!(decode_block_tag(tag).unwrap(), (2, 9));
        assert_eq!(got, data);
        assert!(decode_kv_frame(&frame[..KV_HEADER_LEN - 1]).is_err());
    }
}
