//! Warm KV cache: portable save/load of a request's K/V with compression and
//! optional token filtering. Snapshots are stored per (req_id, layer, token)
//! as f32 K then V; compression uses Q8_0 (same format as live quantized KV).
//!
//! A snapshot survives process restarts and can be injected into a fresh
//! request — the basis for RAG context injection and warm-context reuse.

use crate::{q8_0_pack, q8_0_unpack, PagedKvStore, Q8_0_GROUP};
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{self, Read, Write};

/// Which tokens to keep when archiving a context.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum WarmFilter {
    /// Keep all tokens.
    All,
    /// Keep the first `n` tokens (system prompt / early context).
    FirstN(usize),
    /// Keep the last `n` tokens (recent context).
    LastN(usize),
    /// Keep the first `a` and last `b` tokens.
    FirstLast { first: usize, last: usize },
}

impl Default for WarmFilter {
    fn default() -> Self {
        Self::All
    }
}

/// Compression applied to a warm snapshot.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum WarmCodec {
    RawF32,
    Q8_0,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LayerEntry {
    layer: usize,
    /// Flattened [token][kv_dim*2] f32 (K then V) or Q8_0-packed bytes.
    data: Vec<u8>,
    tokens: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmSnapshot {
    version: u32,
    req_id: u64,
    kv_dim: usize,
    codec: WarmCodec,
    layers: Vec<LayerEntry>,
}

/// Filter token positions for a request based on its live KV length.
fn selected_tokens(kv_len: usize, filter: WarmFilter) -> Vec<usize> {
    let all: Vec<usize> = (0..kv_len).collect();
    match filter {
        WarmFilter::All => all,
        WarmFilter::FirstN(n) => all.into_iter().take(n).collect(),
        WarmFilter::LastN(n) => {
            let skip = kv_len.saturating_sub(n);
            all.into_iter().skip(skip).collect()
        }
        WarmFilter::FirstLast { first, last } => {
            let head: Vec<usize> = (0..kv_len.min(first)).collect();
            let tail_start = kv_len.saturating_sub(last).max(first);
            let tail: Vec<usize> = (tail_start..kv_len).collect();
            let mut out = head;
            out.extend(tail);
            out
        }
    }
}

/// Archive a request's KV cache to a byte buffer with optional filtering and
/// compression. Uses the public get_kv_f32 API so it works on any block layout.
pub fn archive(
    store: &PagedKvStore,
    req_id: u64,
    kv_dim: usize,
    filter: WarmFilter,
    codec: WarmCodec,
) -> Result<WarmSnapshot> {
    // Discover which layers exist for this request.
    let mut layers: Vec<usize> = store
        .tables
        .keys()
        .filter(|(r, _)| *r == req_id)
        .map(|(_, l)| *l)
        .collect();
    layers.sort_unstable();
    if layers.is_empty() {
        return Err(anyhow!("no KV entries for request {req_id}"));
    }

    let mut out_layers = Vec::with_capacity(layers.len());
    for layer in layers {
        let kv_len = store.kv_len(req_id, layer);
        let tokens = selected_tokens(kv_len, filter);
        let token_floats = kv_dim * 2;
        let mut raw = Vec::with_capacity(tokens.len() * token_floats);
        for &t in &tokens {
            let (k, v) = store
                .get_kv_f32(req_id, layer, t, kv_dim)
                .ok_or_else(|| anyhow!("missing KV at layer {layer} token {t}"))?;
            raw.extend_from_slice(&k[..kv_dim]);
            raw.extend_from_slice(&v[..kv_dim.min(v.len())]);
        }
        let data = match codec {
            WarmCodec::RawF32 => raw.iter().flat_map(|x| x.to_le_bytes()).collect(),
            WarmCodec::Q8_0 => {
                let mut packed = Vec::with_capacity(raw.len());
                for group in raw.chunks(Q8_0_GROUP) {
                    packed.extend_from_slice(&q8_0_pack(group));
                }
                packed
            }
        };
        out_layers.push(LayerEntry {
            layer,
            data,
            tokens,
        });
    }
    Ok(WarmSnapshot {
        version: 1,
        req_id,
        kv_dim,
        codec,
        layers: out_layers,
    })
}

impl WarmSnapshot {
    pub fn req_id(&self) -> u64 {
        self.req_id
    }
    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }
    pub fn codec(&self) -> WarmCodec {
        self.codec
    }
    pub fn token_count(&self) -> usize {
        self.layers.first().map_or(0, |l| l.tokens.len())
    }
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Serialize to a versioned binary format (length-prefixed postcard-like).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"NVEWARM1");
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&self.req_id.to_le_bytes());
        buf.extend_from_slice(&(self.kv_dim as u64).to_le_bytes());
        buf.extend_from_slice(
            &(match self.codec {
                WarmCodec::RawF32 => 0u32,
                WarmCodec::Q8_0 => 1,
            })
            .to_le_bytes(),
        );
        buf.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            buf.extend_from_slice(&(l.layer as u32).to_le_bytes());
            buf.extend_from_slice(&(l.tokens.len() as u32).to_le_bytes());
            for &t in &l.tokens {
                buf.extend_from_slice(&(t as u32).to_le_bytes());
            }
            buf.extend_from_slice(&(l.data.len() as u64).to_le_bytes());
            buf.extend_from_slice(&l.data);
        }
        Ok(buf)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut r = io::Cursor::new(bytes);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"NVEWARM1" {
            return Err(anyhow!("bad warm snapshot magic"));
        }
        let read_u32 = |r: &mut io::Cursor<&[u8]>| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |r: &mut io::Cursor<&[u8]>| -> io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let version = read_u32(&mut r)?;
        let req_id = read_u64(&mut r)?;
        let kv_dim = read_u64(&mut r)? as usize;
        let codec = match read_u32(&mut r)? {
            0 => WarmCodec::RawF32,
            1 => WarmCodec::Q8_0,
            _ => return Err(anyhow!("bad codec")),
        };
        let n_layers = read_u32(&mut r)? as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let layer = read_u32(&mut r)? as usize;
            let n_tokens = read_u32(&mut r)? as usize;
            let mut tokens = Vec::with_capacity(n_tokens);
            for _ in 0..n_tokens {
                tokens.push(read_u32(&mut r)? as usize);
            }
            let data_len = read_u64(&mut r)? as usize;
            let mut data = vec![0u8; data_len];
            r.read_exact(&mut data)?;
            layers.push(LayerEntry {
                layer,
                data,
                tokens,
            });
        }
        Ok(Self {
            version,
            req_id,
            kv_dim,
            codec,
            layers,
        })
    }

    /// Inject this snapshot into a target request at `start_pos`, using put_kv_f32.
    /// Returns the number of tokens injected.
    pub fn inject(
        &self,
        store: &mut PagedKvStore,
        target_req: u64,
        start_pos: usize,
    ) -> Result<usize> {
        let token_floats = self.kv_dim * 2;
        let mut count = 0usize;
        for l in &self.layers {
            // Decode the whole layer once into a flat f32 stream, then slice
            // per token. This keeps byte offsets correct for both codecs.
            let flat: Vec<f32> = match self.codec {
                WarmCodec::RawF32 => l
                    .data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                WarmCodec::Q8_0 => {
                    let expected = l.tokens.len() * token_floats;
                    let mut out = Vec::with_capacity(expected);
                    let mut p = 0usize;
                    // Each Q8_0 group is a 2-byte f16 scale + up to 32 i8
                    // values (short trailing groups store no padding).
                    while out.len() < expected && p + 2 <= l.data.len() {
                        let n = (expected - out.len()).min(Q8_0_GROUP);
                        let end = (p + 2 + n).min(l.data.len());
                        out.extend_from_slice(&q8_0_unpack(&l.data[p..end], n));
                        p = end;
                    }
                    out.resize(expected, 0.0);
                    out
                }
            };
            for (i, &tok) in l.tokens.iter().enumerate() {
                let off = i * token_floats;
                if off + token_floats > flat.len() {
                    continue;
                }
                let pos = start_pos + tok;
                store.put_kv_f32(
                    target_req,
                    l.layer,
                    pos,
                    &flat[off..off + self.kv_dim],
                    &flat[off + self.kv_dim..off + token_floats],
                )?;
                count += 1;
            }
        }
        Ok(count)
    }
}

/// Convenience: archive and write to a file.
pub fn save_to_path(
    store: &PagedKvStore,
    req_id: u64,
    kv_dim: usize,
    filter: WarmFilter,
    codec: WarmCodec,
    path: &std::path::Path,
) -> Result<WarmSnapshot> {
    let snap = archive(store, req_id, kv_dim, filter, codec)?;
    let mut f = std::fs::File::create(path)?;
    f.write_all(&snap.to_bytes()?)?;
    Ok(snap)
}

/// Convenience: load a warm snapshot from a file.
pub fn load_from_path(path: &std::path::Path) -> Result<WarmSnapshot> {
    let bytes = std::fs::read(path)?;
    WarmSnapshot::from_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_roundtrip_raw() {
        let mut store = PagedKvStore::new(16, 4096);
        store.allocate_blocks(1, 0, 1).unwrap();
        let dim = 8;
        let k: Vec<f32> = (0..dim).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..dim).map(|i| (i * 2) as f32).collect();
        for t in 0..8 {
            store.put_kv_f32(1, 0, t, &k, &v).unwrap();
        }
        let snap = archive(&store, 1, dim, WarmFilter::All, WarmCodec::RawF32).unwrap();
        let bytes = snap.to_bytes().unwrap();
        let restored = WarmSnapshot::from_bytes(&bytes).unwrap();
        assert_eq!(restored.token_count(), 8);
        let mut target = PagedKvStore::new(16, 4096);
        target.allocate_blocks(2, 0, 3).unwrap();
        let n = restored.inject(&mut target, 2, 10).unwrap();
        assert_eq!(n, 8);
        let (rk, rv) = target.get_kv_f32(2, 0, 11, dim).unwrap();
        assert_eq!(rk, k);
        assert_eq!(rv, v);
    }

    #[test]
    fn snapshot_roundtrip_q8() {
        let mut store = PagedKvStore::new(16, 4096);
        store.allocate_blocks(1, 0, 1).unwrap();
        let dim = 64;
        let k: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.01).collect();
        let v: Vec<f32> = (0..dim).map(|i| (i as f32) * -0.01).collect();
        for t in 0..8 {
            store.put_kv_f32(1, 0, t, &k, &v).unwrap();
        }
        let snap = archive(&store, 1, dim, WarmFilter::LastN(2), WarmCodec::Q8_0).unwrap();
        assert_eq!(snap.token_count(), 2);
        let bytes = snap.to_bytes().unwrap();
        let restored = WarmSnapshot::from_bytes(&bytes).unwrap();
        let mut target = PagedKvStore::new(16, 4096);
        target.allocate_blocks(2, 0, 1).unwrap();
        assert_eq!(restored.inject(&mut target, 2, 0).unwrap(), 2);
        let (rk, _) = target.get_kv_f32(2, 0, 6, dim).unwrap();
        for (a, b) in rk.iter().zip(&k) {
            assert!((a - b).abs() < 0.05);
        }
    }
}
