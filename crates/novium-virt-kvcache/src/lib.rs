//! Paged KV-cache engine: vLLM-style block pool with copy-on-write sharing.
//!
//! Manages fixed-size blocks of KV-cache memory across layers, enabling
//! prefix caching and zero-copy block migration between devices.
//!
//! Blocks can optionally store their contents in packed Q8_0 form (one f16
//! scale plus i8 magnitudes per 32 f32 values), roughly halving KV memory.
//! When quantization is enabled, the raw `Block::data` byte slice contains
//! packed Q8_0 bytes; use [`PagedKvStore::get_kv_f32`] / [`PagedKvStore::put_kv_f32`]
//! to access values as f32.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

#[derive(Debug, thiserror::Error)]
pub enum KvError {
    #[error("block pool exhausted: requested {requested} blocks, available {available}")]
    PoolExhausted { requested: usize, available: usize },
    #[error("invalid block index {0}")]
    InvalidBlock(usize),
    #[error("request {0} not found")]
    RequestNotFound(u64),
    #[error("copy-on-write conflict: block {0} is shared")]
    CoWConflict(usize),
}

/// Configuration for optional Q8_0 quantization of the paged KV store.
///
/// Q8_0 packs 32 f32 values into 34 bytes (one little-endian f16 scale
/// followed by 32 signed 8-bit magnitudes), cutting raw KV memory by
/// roughly 2-4x depending on the baseline element width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Store block data in packed Q8_0 form instead of raw f32 bytes.
    pub quantize: bool,
    /// Logical raw byte capacity of one paged block. For token-aligned K/V
    /// writes this should be a multiple of `kv_dim * 8`.
    pub block_size: usize,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            quantize: false,
            block_size: 4096,
        }
    }
}

// ---------------------------------------------------------------------------
// IEEE-754 binary16 conversion (self-contained so no extra dependency is
// needed; mirrors the conversion used by the GGUF dequantizers).
// ---------------------------------------------------------------------------

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let e = (h >> 10) & 0x1f;
    let m = h & 0x3ff;
    let v = if e == 0 {
        // Subnormal: the smallest subnormal is 2^-24.
        m as f32 * (1.0 / 16_777_216.0)
    } else if e == 31 {
        if m == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        // Bias 15 -> 127; the 10 explicit mantissa bits occupy f32 bits 13..23.
        f32::from_bits(((e as u32 + 112) << 23) | ((m as u32) << 13))
    };
    if h & 0x8000 != 0 {
        -v
    } else {
        v
    }
}

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let fexp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if fexp == 0xff {
        return if mant != 0 { sign | 0x7e00 } else { sign | 0x7c00 };
    }

    let exp = fexp - 127 + 15; // rebias to binary16
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow -> infinity
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // underflow -> signed zero
        }
        // Subnormal binary16: value = m * 2^-24, with a 10-bit mantissa.
        let shift = 14 - exp; // 14..=24
        let round = 1u32 << (shift - 1);
        let m = ((mant | 0x0080_0000) + round) >> shift;
        return if m >= 0x400 {
            sign | 0x0400 // rounding carried into the smallest normal
        } else {
            sign | (m as u16)
        };
    }

    // Normal binary16: round the 23-bit mantissa down to 10 bits.
    let mut m = (mant + 0x1000) >> 13;
    let mut e = exp;
    if m == 0x400 {
        m = 0;
        e += 1;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((e as u16) << 10) | (m as u16)
}

// ---------------------------------------------------------------------------
// Q8_0 block packing / unpacking.
// ---------------------------------------------------------------------------

const Q8_0_GROUP: usize = 32;

/// Pack f32 values into Q8_0 blocks. Every group of up to 32 values becomes
/// one f16 scale followed by that group's i8 magnitudes (no padding is stored
/// for a short trailing group).
fn q8_0_pack(values: &[f32]) -> Vec<u8> {
    let groups = (values.len() + Q8_0_GROUP - 1) / Q8_0_GROUP;
    let mut out = Vec::with_capacity(values.len() + 2 * groups);
    for chunk in values.chunks(Q8_0_GROUP) {
        let amax = chunk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        out.extend_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
        if scale > 0.0 {
            for &v in chunk {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        } else {
            out.resize(out.len() + chunk.len(), 0);
        }
    }
    out
}

/// Unpack at most `count` f32 values from Q8_0 bytes. A short trailing group
/// is inferred from `count` and the number of groups, so no per-block header
/// beyond the f16 scale itself is required.
fn q8_0_unpack(packed: &[u8], count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    let mut p = 0usize;
    while out.len() < count && p + 2 <= packed.len() {
        let scale = f16_bits_to_f32(u16::from_le_bytes([packed[p], packed[p + 1]]));
        p += 2;
        let n = (count - out.len())
            .min(Q8_0_GROUP)
            .min(packed.len() - p);
        for j in 0..n {
            out.push((packed[p + j] as i8) as f32 * scale);
        }
        p += n;
    }
    out.resize(count, 0.0);
    out
}

/// A single fixed-size block of KV-cache memory.
#[derive(Debug, Clone)]
pub struct Block {
    pub data: Vec<u8>,
    pub ref_count: u32,
}

impl Block {
    fn new(_size: usize) -> Self {
        // Blocks start completely unallocated. The pool owns the logical
        // `block_size`; storage is materialized lazily on first mutable
        // access via `ensure_capacity`.
        Self {
            data: Vec::new(),
            ref_count: 1,
        }
    }

    /// Materialize the block's backing storage on first write.
    ///
    /// A fresh (or freshly freed) block has an empty buffer, so we resize it
    /// to `size` zero bytes the first time a mutable reference is handed out.
    /// Blocks that already hold data (raw bytes or packed Q8_0) are left
    /// untouched, so quantization's shorter buffers are never expanded back
    /// to the full logical size.
    fn ensure_capacity(&mut self, size: usize) {
        if self.data.is_empty() {
            self.data.resize(size, 0);
        }
    }
}

/// Block pool: allocates, shares, and frees fixed-size KV-cache blocks.
#[derive(Debug)]
pub struct BlockPool {
    block_size: usize,
    blocks: Vec<Block>,
    free_list: Vec<usize>,
}

impl BlockPool {
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        let blocks = (0..num_blocks).map(|_| Block::new(block_size)).collect();
        Self {
            block_size,
            blocks,
            free_list: (0..num_blocks).rev().collect(),
        }
    }

    pub fn alloc(&mut self) -> Result<usize, KvError> {
        let idx = self.free_list.pop().ok_or(KvError::PoolExhausted {
            requested: 1,
            available: 0,
        })?;
        self.blocks[idx].ref_count = 1;
        Ok(idx)
    }

    pub fn free(&mut self, idx: usize) -> Result<(), KvError> {
        if idx >= self.blocks.len() {
            return Err(KvError::InvalidBlock(idx));
        }
        let block = &mut self.blocks[idx];
        if block.ref_count == 0 {
            return Err(KvError::InvalidBlock(idx));
        }
        block.ref_count -= 1;
        if block.ref_count == 0 {
            // Reclaim the backing storage so it can be reused by a later
            // allocation. `shrink_to_fit` trades a reallocation on free for
            // actually returning the memory (a plain `clear()` would retain
            // the capacity and defeat the lazy-allocation savings).
            block.data.clear();
            block.data.shrink_to_fit();
            self.free_list.push(idx);
        }
        Ok(())
    }

    pub fn share(&mut self, idx: usize) -> Result<(), KvError> {
        if idx >= self.blocks.len() {
            return Err(KvError::InvalidBlock(idx));
        }
        self.blocks[idx].ref_count += 1;
        Ok(())
    }

    pub fn cow(&mut self, idx: usize) -> Result<usize, KvError> {
        if idx >= self.blocks.len() {
            return Err(KvError::InvalidBlock(idx));
        }
        if self.blocks[idx].ref_count == 1 {
            return Ok(idx);
        }
        let new_idx = self.alloc()?;
        let data = self.blocks[idx].data.clone();
        self.blocks[new_idx].data = data;
        self.blocks[idx].ref_count -= 1;
        Ok(new_idx)
    }

    pub fn get(&self, idx: usize) -> Option<&Block> {
        self.blocks.get(idx)
    }

    pub fn get_mut(&mut self, idx: usize) -> Option<&mut Block> {
        let size = self.block_size;
        self.blocks.get_mut(idx).map(|block| {
            block.ensure_capacity(size);
            block
        })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Sum of the actual allocated `data` capacities across all blocks.
    ///
    /// With lazy allocation this stays near zero until blocks are written and
    /// drops again when they are freed, exposing the memory savings to callers.
    pub fn allocated_bytes(&self) -> u64 {
        self.blocks
            .iter()
            .map(|block| block.data.capacity() as u64)
            .sum()
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn free_count(&self) -> usize {
        self.free_list.len()
    }
}

/// Per-request block table mapping logical positions to physical blocks.
#[derive(Debug, Clone, Default)]
pub struct BlockTable {
    pub blocks: Vec<usize>,
}

impl BlockTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn append(&mut self, block_idx: usize) {
        self.blocks.push(block_idx);
    }

    pub fn get(&self, pos: usize) -> Option<usize> {
        self.blocks.get(pos).copied()
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

/// Runtime counters for the prefix cache.
#[derive(Debug, Clone)]
pub struct PrefixStats {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

/// A cached prefix entry: the physical blocks plus bookkeeping for LRU eviction.
#[derive(Debug, Clone)]
struct PrefixEntry {
    blocks: Vec<usize>,
    last_used: Instant,
    /// Monotonic access sequence, used to break ties between equal `Instant`s.
    seq: u64,
}

/// Paged KV-cache store: manages block tables per request per layer.
#[derive(Debug)]
pub struct PagedKvStore {
    pool: BlockPool,
    pub tables: HashMap<(u64, usize), BlockTable>,
    /// Prefix cache keyed by (content hash, layer).
    prefix_cache: HashMap<(u64, usize), PrefixEntry>,
    cache_hits: u64,
    cache_misses: u64,
    cache_evictions: u64,
    /// Monotonic clock for LRU tie-breaking.
    clock: u64,
    /// Monotonic token generator (interior mutability so `gen_token(&self)` works).
    next_token: Cell<u64>,
    /// When true, every block's `data` buffer holds packed Q8_0 bytes rather
    /// than raw little-endian f32 bytes.
    quantized: bool,
}

impl PagedKvStore {
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        Self {
            pool: BlockPool::new(num_blocks, block_size),
            tables: HashMap::new(),
            prefix_cache: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            cache_evictions: 0,
            clock: 0,
            next_token: Cell::new(0),
            quantized: false,
        }
    }

    pub fn allocate_blocks(
        &mut self,
        req_id: u64,
        layer: usize,
        count: usize,
    ) -> Result<Vec<usize>, KvError> {
        let mut indices = Vec::with_capacity(count);
        for _ in 0..count {
            let idx = self.pool.alloc()?;
            indices.push(idx);
        }
        let table = self.tables.entry((req_id, layer)).or_default();
        for &idx in &indices {
            table.append(idx);
        }
        Ok(indices)
    }

    pub fn append_block(&mut self, req_id: u64, layer: usize) -> Result<usize, KvError> {
        let idx = self.pool.alloc()?;
        self.tables
            .entry((req_id, layer))
            .or_default()
            .append(idx);
        Ok(idx)
    }

    pub fn cow_block(
        &mut self,
        req_id: u64,
        layer: usize,
        pos: usize,
    ) -> Result<usize, KvError> {
        let table = self
            .tables
            .get(&(req_id, layer))
            .ok_or(KvError::RequestNotFound(req_id))?;
        let old_idx = table
            .get(pos)
            .ok_or(KvError::InvalidBlock(pos))?;
        let new_idx = self.pool.cow(old_idx)?;
        self.tables
            .get_mut(&(req_id, layer))
            .unwrap()
            .blocks[pos] = new_idx;
        Ok(new_idx)
    }

    pub fn share_block(
        &mut self,
        src_req: u64,
        src_layer: usize,
        src_pos: usize,
        dst_req: u64,
        dst_layer: usize,
    ) -> Result<usize, KvError> {
        let src_table = self
            .tables
            .get(&(src_req, src_layer))
            .ok_or(KvError::RequestNotFound(src_req))?;
        let block_idx = src_table
            .get(src_pos)
            .ok_or(KvError::InvalidBlock(src_pos))?;
        self.pool.share(block_idx)?;
        self.tables
            .entry((dst_req, dst_layer))
            .or_default()
            .append(block_idx);
        Ok(block_idx)
    }

    /// Returns the physical block at logical table position `pos`.
    ///
    /// The returned `data` byte slice is raw little-endian f32 data normally,
    /// but contains **packed Q8_0 bytes** while quantization is enabled (see
    /// [`PagedKvStore::set_quantized`]). Use [`PagedKvStore::get_kv_f32`] to
    /// decode it as f32 regardless of the storage mode.
    pub fn get_block(&self, req_id: u64, layer: usize, pos: usize) -> Option<&Block> {
        self.tables
            .get(&(req_id, layer))
            .and_then(|t| t.get(pos))
            .and_then(|idx| self.pool.get(idx))
    }

    /// Mutable counterpart of [`PagedKvStore::get_block`].
    ///
    /// When quantization is enabled, `data` contains **packed Q8_0 bytes**;
    /// direct byte writes are interpreted by the caller, not as raw f32.
    /// Prefer [`PagedKvStore::put_kv_f32`] for f32 K/V data.
    pub fn get_block_mut(
        &mut self,
        req_id: u64,
        layer: usize,
        pos: usize,
    ) -> Option<&mut Block> {
        let idx = self
            .tables
            .get(&(req_id, layer))
            .and_then(|t| t.get(pos));
        if let Some(idx) = idx {
            self.pool.get_mut(idx)
        } else {
            None
        }
    }

    pub fn free_request(&mut self, req_id: u64) -> Result<(), KvError> {
        let keys: Vec<(u64, usize)> = self
            .tables
            .keys()
            .filter(|(r, _)| *r == req_id)
            .copied()
            .collect();
        for key in keys {
            if let Some(table) = self.tables.remove(&key) {
                for idx in table.blocks {
                    self.pool.free(idx)?;
                }
            }
        }
        Ok(())
    }

    pub fn block_size(&self) -> usize {
        self.pool.block_size()
    }

    pub fn total_blocks(&self) -> usize {
        self.pool.total_blocks()
    }

    pub fn free_count(&self) -> usize {
        self.pool.free_count()
    }

    /// Actual bytes allocated for block data across the whole pool.
    ///
    /// See [`BlockPool::allocated_bytes`]; useful for observing that unused
    /// blocks consume no backing storage.
    pub fn allocated_bytes(&self) -> u64 {
        self.pool.allocated_bytes()
    }

    /// Stable FNV-1a hash of a token sequence (prefix-cache key).
    pub fn hash_tokens(tokens: &[u32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &t in tokens {
            h ^= t as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Attach cached, already-shared blocks to a request's table (no extra ref).
    pub fn adopt_prefix(
        &mut self,
        req_id: u64,
        layer: usize,
        blocks: Vec<usize>,
    ) -> std::result::Result<(), KvError> {
        let table = self.tables.entry((req_id, layer)).or_default();
        for b in blocks {
            if b >= self.pool.total_blocks() {
                return Err(KvError::InvalidBlock(b));
            }
            table.append(b);
        }
        Ok(())
    }

    /// Number of cached tokens for a request/layer (8 tokens per block by default).
    pub fn kv_len(&self, req_id: u64, layer: usize) -> usize {
        self.tables.get(&(req_id, layer)).map_or(0, |t| t.len()) * 8
    }

    /// Truncate every layer table for a request to `keep_tokens` tokens,
    /// freeing the removed blocks. Returns the number of blocks freed.
    pub fn truncate_request(
        &mut self,
        req_id: u64,
        keep_tokens: usize,
    ) -> std::result::Result<usize, KvError> {
        let keep_blocks = (keep_tokens + 7) / 8;
        let keys: Vec<(u64, usize)> = self.tables.keys()
            .filter(|(r, _)| *r == req_id)
            .copied()
            .collect();
        let mut freed = 0usize;
        for key in keys {
            if let Some(table) = self.tables.get_mut(&key) {
                while table.blocks.len() > keep_blocks {
                    let idx = table.blocks.pop().unwrap();
                    self.pool.free(idx)?;
                    freed += 1;
                }
            }
        }
        Ok(freed)
    }

    /// Free all KV tables for a request.
    pub fn reset_request(&mut self, req_id: u64) -> std::result::Result<(), KvError> {
        self.free_request(req_id)
    }

    /// FNV-1a hash of the block ids and block data in `[pos, pos + count)`.
    ///
    /// Returns `None` if the requested table/range is invalid. FNV-1a is used
    /// deliberately (no `RandomState`) so hashes are stable across processes.
    pub fn hash_blocks(
        &self,
        req_id: u64,
        layer: usize,
        pos: usize,
        count: usize,
    ) -> Option<u64> {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

        let table = self.tables.get(&(req_id, layer))?;
        let end = pos.checked_add(count)?;
        if end > table.len() {
            return None;
        }

        let mut hash = FNV_OFFSET;
        let mut mix = |byte: u8| {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        };

        for &idx in &table.blocks[pos..end] {
            // Mix in the physical block id (little-endian u64, for determinism).
            for byte in (idx as u64).to_le_bytes() {
                mix(byte);
            }
            // Mix in the block's contents.
            let block = self.pool.get(idx)?;
            for &byte in &block.data {
                mix(byte);
            }
        }
        Some(hash)
    }

    /// Store (or replace) a cached prefix, taking a reference on each block.
    pub fn cache_prefix(&mut self, hash: u64, layer: usize, blocks: Vec<usize>) -> std::result::Result<(), KvError> {
        for &idx in &blocks {
            if idx >= self.pool.total_blocks() {
                return Err(KvError::InvalidBlock(idx));
            }
        }

        // Replacing an existing entry releases the old entry's cache references.
        if let Some(old) = self.prefix_cache.remove(&(hash, layer)) {
            for idx in old.blocks {
                self.pool.free(idx)?;
            }
        }

        // The cache holds one reference on every block it remembers. This keeps
        // cached data alive after the originating request is freed, and lets
        // `evict_lru` recognize blocks that are held only by the cache.
        for &idx in &blocks {
            self.pool.share(idx)?;
        }

        let seq = self.clock;
        self.clock += 1;
        self.prefix_cache.insert(
            (hash, layer),
            PrefixEntry {
                blocks,
                last_used: Instant::now(),
                seq,
            },
        );
        Ok(())
    }

    /// Look up a cached prefix, bumping its LRU timestamp and sharing its blocks.
    pub fn lookup_prefix(&mut self, hash: u64, layer: usize) -> Option<Vec<usize>> {
        let seq = self.clock;
        self.clock += 1;

        if !self.prefix_cache.contains_key(&(hash, layer)) {
            self.cache_misses += 1;
            return None;
        }

        let entry = self
            .prefix_cache
            .get_mut(&(hash, layer))
            .expect("key was just checked");
        entry.last_used = Instant::now();
        entry.seq = seq;

        // Share every cached block so the caller can safely add them to a table.
        for &idx in &entry.blocks {
            // Blocks in the cache were validated on insertion, so this cannot
            // fail for an out-of-range index.
            let _ = self.pool.share(idx);
        }

        self.cache_hits += 1;
        Some(entry.blocks.clone())
    }

    /// Evict the oldest prefix entries whose blocks are held only by the cache
    /// (`ref_count == 1`) and are not referenced by any live request table.
    ///
    /// Returns the number of entries evicted.
    pub fn evict_lru(&mut self, max_entries: usize) -> std::result::Result<usize, KvError> {
        if max_entries == 0 {
            return Ok(0);
        }

        // Blocks reachable from any live request table must never be freed.
        let live: HashSet<usize> = self
            .tables
            .values()
            .flat_map(|table| table.blocks.iter().copied())
            .collect();

        // Oldest first; `seq` deterministically breaks equal timestamps.
        let mut keys: Vec<(u64, usize)> = self.prefix_cache.keys().copied().collect();
        keys.sort_by_key(|key| {
            let entry = &self.prefix_cache[key];
            (entry.last_used, entry.seq)
        });

        let mut evicted = 0usize;
        for key in keys {
            if evicted >= max_entries {
                break;
            }
            let can_evict = match self.prefix_cache.get(&key) {
                Some(entry) => entry.blocks.iter().all(|&idx| {
                    !live.contains(&idx)
                        && self
                            .pool
                            .get(idx)
                            .map_or(false, |block| block.ref_count == 1)
                }),
                None => continue,
            };
            if !can_evict {
                continue;
            }
            if let Some(entry) = self.prefix_cache.remove(&key) {
                for idx in entry.blocks {
                    self.pool.free(idx)?;
                }
                self.cache_evictions += 1;
                evicted += 1;
            }
        }
        Ok(evicted)
    }

    /// Reserve `count` blocks, evicting cached prefixes first when the free
    /// list is too short. Returns `PoolExhausted` if eviction cannot help.
    pub fn reserve_blocks(&mut self, count: usize) -> std::result::Result<Vec<usize>, KvError> {
        while self.free_count() < count {
            if self.evict_lru(1)? == 0 {
                break;
            }
        }
        if self.free_count() < count {
            return Err(KvError::PoolExhausted {
                requested: count,
                available: self.free_count(),
            });
        }

        let mut indices = Vec::with_capacity(count);
        for _ in 0..count {
            indices.push(self.pool.alloc()?);
        }
        Ok(indices)
    }

    /// Fork all of `src`'s per-layer tables into `dst`, sharing (CoW-ready)
    /// every block rather than copying its data.
    pub fn fork_request(&mut self, src: u64, dst: u64) -> std::result::Result<(), KvError> {
        let src_keys: Vec<(u64, usize)> = self
            .tables
            .keys()
            .filter(|(req, _)| *req == src)
            .copied()
            .collect();
        if src_keys.is_empty() {
            return Err(KvError::RequestNotFound(src));
        }

        for key in src_keys {
            let layer = key.1;
            let blocks = self.tables[&key].blocks.clone();
            for &idx in &blocks {
                self.pool.share(idx)?;
            }
            let dst_table = self.tables.entry((dst, layer)).or_default();
            for idx in blocks {
                dst_table.append(idx);
            }
        }
        Ok(())
    }

    /// Generate the next unique token id.
    pub fn gen_token(&self) -> u64 {
        let token = self.next_token.get();
        self.next_token.set(token + 1);
        token
    }

    /// Snapshot of the prefix-cache counters.
    pub fn stats(&self) -> PrefixStats {
        PrefixStats {
            entries: self.prefix_cache.len(),
            hits: self.cache_hits,
            misses: self.cache_misses,
            evictions: self.cache_evictions,
        }
    }

    // -----------------------------------------------------------------------
    // Optional Q8_0 KV storage
    // -----------------------------------------------------------------------

    /// Returns `true` when block data is stored in packed Q8_0 form.
    pub fn is_quantized(&self) -> bool {
        self.quantized
    }

    /// Enable or disable Q8_0 quantization for every block in the pool.
    ///
    /// Enabling converts each block's raw f32 bytes into packed Q8_0 data and
    /// shrinks its `data` buffer accordingly; disabling expands it back to raw
    /// f32. Values survive the roundtrip to Q8_0 precision (worst-case error
    /// is about half a quantization step, i.e. ~0.4% of a group's maximum).
    /// Calling this with the current mode is a no-op.
    pub fn set_quantized(&mut self, enabled: bool) {
        if self.quantized == enabled {
            return;
        }

        let floats_per_block = self.pool.block_size() / 4;
        let raw_len = floats_per_block * 4;

        for idx in 0..self.pool.total_blocks() {
            let block = match self.pool.get_mut(idx) {
                Some(b) => b,
                None => continue,
            };
            if enabled {
                let floats: Vec<f32> = block
                    .data
                    .chunks_exact(4)
                    .take(floats_per_block)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                block.data = q8_0_pack(&floats);
            } else {
                let floats = q8_0_unpack(&block.data, floats_per_block);
                let mut raw = Vec::with_capacity(raw_len);
                for x in floats {
                    raw.extend_from_slice(&x.to_le_bytes());
                }
                raw.resize(raw_len, 0);
                block.data = raw;
            }
        }
        self.quantized = enabled;
    }

    /// Write `values` f32 words into the logical per-request KV stream that
    /// starts at f32 index 0 of the block table. Each block contributes
    /// `block_size / 4` f32 words, so writes crossing a block boundary are
    /// transparently split across consecutive physical blocks.
    fn write_f32_stream(
        &mut self,
        req_id: u64,
        layer: usize,
        start: usize,
        values: &[f32],
    ) -> Result<(), KvError> {
        let floats_per_block = self.pool.block_size() / 4;
        if floats_per_block == 0 || values.is_empty() {
            return Ok(());
        }
        let quantized = self.quantized;
        let mut done = 0usize;

        while done < values.len() {
            let abs = start
                .checked_add(done)
                .ok_or(KvError::InvalidBlock(done))?;
            let block_pos = abs / floats_per_block;
            let off = abs % floats_per_block;
            let n = (floats_per_block - off).min(values.len() - done);

            let phys = self
                .tables
                .get(&(req_id, layer))
                .ok_or(KvError::RequestNotFound(req_id))?
                .get(block_pos)
                .ok_or(KvError::InvalidBlock(block_pos))?;
            let block = self
                .pool
                .get_mut(phys)
                .ok_or(KvError::InvalidBlock(phys))?;

            if quantized {
                let mut floats = q8_0_unpack(&block.data, floats_per_block);
                floats[off..off + n].copy_from_slice(&values[done..done + n]);
                block.data = q8_0_pack(&floats);
            } else {
                for i in 0..n {
                    let b = (off + i) * 4;
                    if b + 4 <= block.data.len() {
                        block.data[b..b + 4]
                            .copy_from_slice(&values[done + i].to_le_bytes());
                    }
                }
            }
            done += n;
        }
        Ok(())
    }

    /// Inverse of `write_f32_stream`.
    fn read_f32_stream(
        &self,
        req_id: u64,
        layer: usize,
        start: usize,
        count: usize,
    ) -> Option<Vec<f32>> {
        let floats_per_block = self.pool.block_size() / 4;
        if floats_per_block == 0 || count == 0 {
            return Some(Vec::new());
        }
        let mut out = Vec::with_capacity(count);
        let mut done = 0usize;

        while done < count {
            let abs = start.checked_add(done)?;
            let block_pos = abs / floats_per_block;
            let off = abs % floats_per_block;

            let phys = self.tables.get(&(req_id, layer))?.get(block_pos)?;
            let block = self.pool.get(phys)?;
            let floats: Vec<f32> = if self.quantized {
                q8_0_unpack(&block.data, floats_per_block)
            } else {
                let mut v = Vec::with_capacity(floats_per_block);
                for c in block.data.chunks_exact(4).take(floats_per_block) {
                    v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                v
            };
            if off >= floats.len() {
                return None;
            }
            let n = (floats.len() - off).min(count - done);
            out.extend_from_slice(&floats[off..off + n]);
            done += n;
        }
        Some(out)
    }

    /// Store the K and V vectors for one token at logical position `pos`.
    ///
    /// The token's `k` f32 values are written first, followed by its `v`
    /// f32 values, matching the LLM engine's `token_bytes = kv_dim * 8`
    /// layout (K = `kv_dim * 4` bytes, V = `kv_dim * 4` bytes). `pos` is a
    /// token index: `block_size / (kv_dim * 8)` tokens fit in each block, and
    /// writes spanning a block boundary are split across consecutive blocks.
    /// Data is packed to Q8_0 on the fly when quantization is enabled.
    pub fn put_kv_f32(
        &mut self,
        req_id: u64,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvError> {
        let kv_dim = k.len();
        if kv_dim == 0 || v.is_empty() {
            return Ok(());
        }
        let token_floats = kv_dim
            .checked_mul(2)
            .ok_or(KvError::InvalidBlock(pos))?;
        let start = pos
            .checked_mul(token_floats)
            .ok_or(KvError::InvalidBlock(pos))?;

        let mut token = Vec::with_capacity(token_floats);
        token.extend_from_slice(k);
        token.extend_from_slice(&v[..v.len().min(kv_dim)]);
        token.resize(token_floats, 0.0);
        self.write_f32_stream(req_id, layer, start, &token)
    }

    /// Inverse of [`PagedKvStore::put_kv_f32`]: read the K and V vectors for
    /// the token at `pos`, unpacking Q8_0 data when quantization is enabled.
    pub fn get_kv_f32(
        &self,
        req_id: u64,
        layer: usize,
        pos: usize,
        kv_dim: usize,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        if kv_dim == 0 {
            return Some((Vec::new(), Vec::new()));
        }
        let token_floats = kv_dim.checked_mul(2)?;
        let start = pos.checked_mul(token_floats)?;
        let token = self.read_f32_stream(req_id, layer, start, token_floats)?;
        if token.len() < token_floats {
            return None;
        }
        Some((
            token[..kv_dim].to_vec(),
            token[kv_dim..token_floats].to_vec(),
        ))
    }

    /// Estimate of bytes saved by Q8_0 packing across all live blocks.
    ///
    /// This is the sum of `raw block size - packed data length` over every
    /// block with a non-zero reference count. It is zero while quantization
    /// is disabled (packed and raw buffer lengths then coincide).
    pub fn kv_bytes_saved(&self) -> u64 {
        let raw = self.pool.block_size() as u64;
        let mut saved = 0u64;
        for idx in 0..self.pool.total_blocks() {
            if let Some(block) = self.pool.get(idx) {
                if block.ref_count > 0 {
                    saved += raw.saturating_sub(block.data.len() as u64);
                }
            }
        }
        saved
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_block_pool_no_leaks(num_blocks in 1..64usize, ops in 1..200usize) {
            let mut pool = BlockPool::new(num_blocks, 64);
            let mut live = Vec::new();
            for _ in 0..ops {
                if live.is_empty() || rand::random::<bool>() {
                    if let Ok(idx) = pool.alloc() {
                        live.push(idx);
                    }
                } else {
                    let i = rand::random::<usize>() % live.len();
                    let idx = live.remove(i);
                    pool.free(idx).unwrap();
                }
            }
            for idx in live {
                pool.free(idx).unwrap();
            }
            prop_assert_eq!(pool.free_count(), num_blocks);
        }
    }

    #[test]
    fn test_block_pool_alloc_free() {
        let mut pool = BlockPool::new(4, 128);
        assert_eq!(pool.free_count(), 4);
        let b0 = pool.alloc().unwrap();
        let b1 = pool.alloc().unwrap();
        assert_eq!(pool.free_count(), 2);
        pool.free(b0).unwrap();
        assert_eq!(pool.free_count(), 3);
        pool.free(b1).unwrap();
        assert_eq!(pool.free_count(), 4);
    }

    #[test]
    fn test_block_pool_exhaustion() {
        let mut pool = BlockPool::new(1, 64);
        pool.alloc().unwrap();
        assert!(matches!(
            pool.alloc(),
            Err(KvError::PoolExhausted { .. })
        ));
    }

    #[test]
    fn test_lazy_block_allocation_reclaims_memory() {
        // A large pool must not allocate all of its backing storage up front.
        let mut pool = BlockPool::new(4096, 4096);
        assert_eq!(pool.total_blocks(), 4096);
        let initial = pool.allocated_bytes();
        assert!(
            initial < 4096,
            "expected near-zero allocation at construction, got {} bytes",
            initial
        );

        // First mutable access materializes exactly one block's storage.
        let idx = pool.alloc().unwrap();
        pool.get_mut(idx).unwrap().data[0] = 42;
        let allocated = pool.allocated_bytes();
        assert!(
            allocated >= 4096,
            "expected at least one block allocated, got {} bytes",
            allocated
        );
        assert!(
            allocated <= 2 * 4096,
            "expected roughly one block allocated, got {} bytes",
            allocated
        );

        // Freeing the block returns its storage.
        pool.free(idx).unwrap();
        let after_free = pool.allocated_bytes();
        assert!(
            after_free < allocated,
            "expected allocation to drop after free: {} vs {}",
            after_free,
            allocated
        );
        assert!(
            after_free < 4096,
            "expected near-zero allocation after free, got {} bytes",
            after_free
        );
    }

    #[test]
    fn test_cow_creates_new_block() {
        let mut pool = BlockPool::new(4, 32);
        let b0 = pool.alloc().unwrap();
        pool.get_mut(b0).unwrap().data[0] = 42;
        pool.share(b0).unwrap();
        let b1 = pool.cow(b0).unwrap();
        assert_ne!(b0, b1);
        assert_eq!(pool.get(b1).unwrap().data[0], 42);
        assert_eq!(pool.get(b0).unwrap().ref_count, 1);
    }

    #[test]
    fn test_cow_single_ref_returns_same() {
        let mut pool = BlockPool::new(4, 32);
        let b0 = pool.alloc().unwrap();
        let b1 = pool.cow(b0).unwrap();
        assert_eq!(b0, b1);
    }

    #[test]
    fn test_paged_kv_store_basic() {
        let mut store = PagedKvStore::new(16, 256);
        let blocks = store.allocate_blocks(1, 0, 3).unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(store.free_count(), 13);
        store.get_block_mut(1, 0, 0).unwrap().data[0] = 99;
        assert_eq!(store.get_block(1, 0, 0).unwrap().data[0], 99);
    }

    #[test]
    fn test_share_block_between_requests() {
        let mut store = PagedKvStore::new(16, 128);
        store.allocate_blocks(1, 0, 2).unwrap();
        store.get_block_mut(1, 0, 0).unwrap().data[0] = 77;
        store.share_block(1, 0, 0, 2, 0).unwrap();
        assert_eq!(store.get_block(2, 0, 0).unwrap().data[0], 77);
    }

    #[test]
    fn test_free_request() {
        let mut store = PagedKvStore::new(8, 64);
        store.allocate_blocks(1, 0, 2).unwrap();
        store.allocate_blocks(1, 1, 1).unwrap();
        store.free_request(1).unwrap();
        assert_eq!(store.free_count(), 8);
    }

    #[test]
    fn test_hash_blocks_stable_and_content_sensitive() {
        let mut s1 = PagedKvStore::new(8, 8);
        let mut s2 = PagedKvStore::new(8, 8);
        let b1 = s1.allocate_blocks(1, 0, 2).unwrap();
        let b2 = s2.allocate_blocks(1, 0, 2).unwrap();
        s1.get_block_mut(1, 0, 0).unwrap().data[0] = 7;
        s2.get_block_mut(1, 0, 0).unwrap().data[0] = 7;
        assert_eq!(b1, b2);
        assert_eq!(s1.hash_blocks(1, 0, 0, 2), s2.hash_blocks(1, 0, 0, 2));

        // Changing block data changes the hash.
        s2.get_block_mut(1, 0, 1).unwrap().data[0] = 9;
        assert_ne!(s1.hash_blocks(1, 0, 0, 2), s2.hash_blocks(1, 0, 0, 2));

        // Out-of-range / missing ranges yield None.
        assert!(s1.hash_blocks(1, 0, 1, 5).is_none());
        assert!(s1.hash_blocks(42, 0, 0, 1).is_none());
    }

    #[test]
    fn test_prefix_cache_hit_after_share() {
        let mut store = PagedKvStore::new(16, 64);
        let blocks = store.allocate_blocks(1, 0, 2).unwrap();
        store.get_block_mut(1, 0, 0).unwrap().data[0] = 11;
        store.get_block_mut(1, 0, 1).unwrap().data[0] = 22;

        let h = store.hash_blocks(1, 0, 0, 2).unwrap();
        store.cache_prefix(h, 0, blocks.clone()).unwrap();

        // Share the same prefix into a second request (vLLM-style reuse).
        store.share_block(1, 0, 0, 2, 0).unwrap();
        store.share_block(1, 0, 1, 2, 0).unwrap();
        assert_eq!(store.get_block(2, 0, 0).unwrap().data[0], 11);
        assert_eq!(store.get_block(2, 0, 1).unwrap().data[0], 22);

        let got = store.lookup_prefix(h, 0).unwrap();
        assert_eq!(got, blocks);
        let stats = store.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.hits, 1);

        assert!(store.lookup_prefix(h.wrapping_add(1), 0).is_none());
        assert_eq!(store.stats().misses, 1);
    }

    #[test]
    fn test_lru_eviction_frees_blocks() {
        let mut store = PagedKvStore::new(2, 32);

        let a = store.allocate_blocks(1, 0, 1).unwrap();
        let h1 = store.hash_blocks(1, 0, 0, 1).unwrap();
        store.cache_prefix(h1, 0, a).unwrap();
        store.free_request(1).unwrap(); // cache is now the sole owner of block a

        let b = store.allocate_blocks(2, 0, 1).unwrap();
        let h2 = store.hash_blocks(2, 0, 0, 1).unwrap();
        store.cache_prefix(h2, 0, b).unwrap();
        store.free_request(2).unwrap();

        assert_eq!(store.free_count(), 0);
        assert_eq!(store.stats().entries, 2);

        // h1 is the oldest entry; evicting it frees its block.
        let n = store.evict_lru(1).unwrap();
        assert_eq!(n, 1);
        assert_eq!(store.free_count(), 1);
        assert_eq!(store.stats().entries, 1);
        assert_eq!(store.stats().evictions, 1);
        assert!(store.lookup_prefix(h1, 0).is_none());
        assert!(store.lookup_prefix(h2, 0).is_some());
    }

    #[test]
    fn test_evict_lru_skips_blocks_in_live_tables() {
        let mut store = PagedKvStore::new(4, 32);
        let blocks = store.allocate_blocks(1, 0, 1).unwrap();
        let h = store.hash_blocks(1, 0, 0, 1).unwrap();
        store.cache_prefix(h, 0, blocks).unwrap();
        // Request 1 is still live, so the cached block has ref_count == 2 and
        // must survive eviction.
        assert_eq!(store.get_block(1, 0, 0).unwrap().ref_count, 2);
        assert_eq!(store.evict_lru(10).unwrap(), 0);
        assert_eq!(store.stats().entries, 1);
        assert_eq!(store.free_count(), 3);
    }

    #[test]
    fn test_fork_shares_data_and_is_cow_ready() {
        let mut store = PagedKvStore::new(16, 64);
        let blocks = store.allocate_blocks(1, 0, 2).unwrap();
        store.get_block_mut(1, 0, 0).unwrap().data[0] = 55;
        store.get_block_mut(1, 0, 1).unwrap().data[0] = 66;

        store.fork_request(1, 2).unwrap();
        assert_eq!(store.get_block(2, 0, 0).unwrap().data[0], 55);
        assert_eq!(store.get_block(2, 0, 1).unwrap().data[0], 66);
        assert_eq!(store.get_block(1, 0, 0).unwrap().ref_count, 2);

        // A copy-on-write on the fork must not affect the source.
        let new_idx = store.cow_block(2, 0, 0).unwrap();
        assert_ne!(new_idx, blocks[0]);
        store.get_block_mut(2, 0, 0).unwrap().data[0] = 99;
        assert_eq!(store.get_block(1, 0, 0).unwrap().data[0], 55);
        assert_eq!(store.get_block(2, 0, 0).unwrap().data[0], 99);

        assert!(matches!(
            store.fork_request(999, 3),
            Err(KvError::RequestNotFound(999))
        ));
    }

    #[test]
    fn test_reserve_evicts_cache_before_failing() {
        let mut store = PagedKvStore::new(4, 64);
        let blocks = store.allocate_blocks(1, 0, 4).unwrap();
        assert_eq!(store.free_count(), 0);

        let h = store.hash_blocks(1, 0, 0, 4).unwrap();
        store.cache_prefix(h, 0, blocks).unwrap();
        store.free_request(1).unwrap(); // cache is the sole owner; nothing free yet
        assert_eq!(store.free_count(), 0);

        // Not enough free blocks: reserve must evict the cached prefix first.
        let reserved = store.reserve_blocks(2).unwrap();
        assert_eq!(reserved.len(), 2);
        assert_eq!(store.free_count(), 2);
        assert_eq!(store.stats().evictions, 1);
        assert_eq!(store.stats().entries, 0);

        // More than the whole pool: genuinely impossible.
        assert!(matches!(
            store.reserve_blocks(5),
            Err(KvError::PoolExhausted { .. })
        ));
    }

    #[test]
    fn test_gen_token() {
        let store = PagedKvStore::new(4, 32);
        assert_eq!(store.gen_token(), 0);
        assert_eq!(store.gen_token(), 1);
        assert_eq!(store.gen_token(), 2);
    }

    #[test]
    fn test_kv_cache_config_default() {
        let cfg = KvCacheConfig::default();
        assert!(!cfg.quantize);
        assert!(cfg.block_size > 0);
        // A multiple of 128 keeps Q8_0 groups aligned with block boundaries.
        assert_eq!(cfg.block_size % 128, 0);
    }

    #[test]
    fn test_q8_0_roundtrip_error() {
        let kv_dim = 64usize;
        let tpb = 4usize;
        let block_bytes = kv_dim * 8 * tpb;
        let mut s = PagedKvStore::new(2, block_bytes);
        s.allocate_blocks(1, 0, 2).unwrap();

        // Fill every block with deterministic f32 data via the raw-byte API.
        let mut original: Vec<Vec<f32>> = Vec::new();
        for idx in 0..s.total_blocks() {
            let vals: Vec<f32> = (0..block_bytes / 4)
                .map(|i| {
                    let n = (idx * 7919 + i * 104_729) % 2001;
                    (n as f32 - 1000.0) / 1000.0
                })
                .collect();
            original.push(vals.clone());
            let b = s.pool.get_mut(idx).unwrap();
            for (j, &x) in vals.iter().enumerate() {
                b.data[j * 4..j * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
        }

        assert!(!s.is_quantized());
        s.set_quantized(true);
        assert!(s.is_quantized());
        assert!(s.kv_bytes_saved() > 0);
        // Enabling twice is a no-op and must not reinterpret packed bytes.
        s.set_quantized(true);
        s.set_quantized(false);
        assert!(!s.is_quantized());

        let mut max_rel = 0.0f32;
        for (idx, vals) in original.iter().enumerate() {
            let amax = vals.iter().fold(0.0f32, |a, &x| a.max(x.abs())).max(1e-6);
            let b = s.pool.get(idx).unwrap();
            for (j, &x) in vals.iter().enumerate() {
                let got = f32::from_le_bytes([
                    b.data[j * 4],
                    b.data[j * 4 + 1],
                    b.data[j * 4 + 2],
                    b.data[j * 4 + 3],
                ]);
                max_rel = max_rel.max((got - x).abs() / amax);
            }
        }
        // An 8-bit magnitude gives a worst-case error of ~1/254 of the
        // group maximum; allow a little headroom for f16 scale rounding.
        assert!(max_rel < 5e-3, "roundtrip relative error too large: {}", max_rel);
    }

    #[test]
    fn test_put_get_kv_f32_quantized_and_raw() {
        let kv_dim = 32usize;
        let tpb = 4usize;
        let block_bytes = kv_dim * 8 * tpb; // four tokens per block

        for &quant in &[false, true] {
            let mut s = PagedKvStore::new(4, block_bytes);
            s.allocate_blocks(7, 0, 2).unwrap(); // 8 token slots across 2 blocks
            s.set_quantized(quant);
            let tol = if quant { 5e-3 } else { 0.0 };

            let token_k = |pos: usize| -> Vec<f32> {
                (0..kv_dim)
                    .map(|i| ((i + pos * 3) % 97) as f32 / 97.0 - 0.5)
                    .collect()
            };
            let token_v = |pos: usize| -> Vec<f32> {
                (0..kv_dim)
                    .map(|i| ((i * 7 + pos * 11) % 89) as f32 / 89.0 - 0.5)
                    .collect()
            };

            for pos in 0..8 {
                let k = token_k(pos);
                let v = token_v(pos);
                s.put_kv_f32(7, 0, pos, &k, &v).unwrap();
                let (gk, gv) = s.get_kv_f32(7, 0, pos, kv_dim).unwrap();
                assert_eq!(gk.len(), kv_dim);
                assert_eq!(gv.len(), kv_dim);
                for i in 0..kv_dim {
                    assert!((gk[i] - k[i]).abs() <= tol, "K pos {} i {}", pos, i);
                    assert!((gv[i] - v[i]).abs() <= tol, "V pos {} i {}", pos, i);
                }
            }

            // Re-read every token: later writes (including block repacking
            // under quantization) must not corrupt earlier tokens.
            for pos in 0..8 {
                let k = token_k(pos);
                let v = token_v(pos);
                let (gk, gv) = s.get_kv_f32(7, 0, pos, kv_dim).unwrap();
                for i in 0..kv_dim {
                    assert!((gk[i] - k[i]).abs() <= tol, "K reread pos {}", pos);
                    assert!((gv[i] - v[i]).abs() <= tol, "V reread pos {}", pos);
                }
            }
        }
    }

    #[test]
    fn test_put_get_kv_f32_across_block_boundary() {
        // kv_dim such that a token does not divide the block evenly, forcing
        // a single token's K/V stream to straddle two blocks.
        let kv_dim = 24usize; // 48 f32 per token
        let block_bytes = 128usize; // 32 f32 per block -> tokens span blocks
        let mut s = PagedKvStore::new(4, block_bytes);
        s.allocate_blocks(1, 0, 3).unwrap();
        s.set_quantized(true);

        let k: Vec<f32> = (0..kv_dim).map(|i| (i as f32 - 12.0) / 12.0).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| (12.0 - i as f32) / 12.0).collect();
        s.put_kv_f32(1, 0, 1, &k, &v).unwrap();
        let (gk, gv) = s.get_kv_f32(1, 0, 1, kv_dim).unwrap();
        for i in 0..kv_dim {
            assert!((gk[i] - k[i]).abs() < 5e-3);
            assert!((gv[i] - v[i]).abs() < 5e-3);
        }
    }

    #[test]
    fn test_kv_bytes_saved() {
        let kv_dim = 32usize;
        let block_bytes = kv_dim * 8 * 2;
        let mut s = PagedKvStore::new(2, block_bytes);
        s.allocate_blocks(1, 0, 2).unwrap();
        let k = vec![0.25f32; kv_dim];
        let v = vec![-0.75f32; kv_dim];
        for pos in 0..4 {
            s.put_kv_f32(1, 0, pos, &k, &v).unwrap();
        }

        assert_eq!(s.kv_bytes_saved(), 0);
        s.set_quantized(true);
        let saved = s.kv_bytes_saved();
        assert!(saved > 0, "expected positive savings, got {}", saved);
        // Both live blocks are smaller than their raw capacity.
        assert!(s.get_block(1, 0, 0).unwrap().data.len() < block_bytes);
        s.set_quantized(false);
        assert_eq!(s.kv_bytes_saved(), 0);
        assert_eq!(s.get_block(1, 0, 0).unwrap().data.len(), block_bytes);
    }
}
