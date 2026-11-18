//! The fixed-shape inference engine.
//!
//! All backing storage uses fixed inline capacities (see the `NANO_MAX_*`
//! constants) rather than const-generic array lengths. Stable Rust does not
//! permit const-generic parameters in const operations such as array
//! lengths, so the geometry generics are used only for **runtime** shape
//! validation and indexing. [`NanoEngine::load`] rejects any geometry that
//! does not fit these capacities.
//!
//! ## Performance features
//!
//! - **Optional Q8_0 KV cache.** [`NanoEngine::set_kv_quantized`] switches the
//!   K/V cache from `f32` (4 bytes/value) to packed Q8_0 blocks (34 bytes
//!   per 32 values, ~1.06 bytes/value), cutting its live footprint ~4x.
//! - **Dequantized-row scratch cache.** A tiny direct-mapped cache holds the
//!   most recently dequantized weight rows so repeated matvec reads of the
//!   same `(tensor, row)` within a decode step do not re-run dequantization.
//!   It is invalidated by [`NanoEngine::reset`] (and therefore by
//!   [`NanoEngine::load`], which resets).

use crate::{math, quant, NanoError, NanoResult};

/// Maximum number of resolved tensor descriptors (`1 + 9 * LAYERS + 2`).
pub const NANO_MAX_DESCS: usize = 64;

/// Maximum number of f32 elements in each of the K and V caches
/// (`HEADS * CTX * KV_DIM`). 8_192 elements = 32 KiB per cache; the WASM
/// default geometry needs 1 * 64 * 64 = 4_096, leaving 2x headroom.
pub const NANO_MAX_KV: usize = 1 << 13;

/// Maximum number of f32 elements in the reusable dequantization workspace
/// (used for the small normalization vectors). 16_384 elements = 64 KiB; the
/// WASM default's largest single read is `VOCAB * DIM = 16_384`, so this
/// still accepts the default geometry. Matvec no longer materializes whole
/// weight tensors here — it streams one dequantized row at a time through
/// the row scratch cache — so the previous 256 KiB capacity was wasteful.
pub const NANO_MAX_WEIGHTS: usize = 1 << 14;

/// Maximum number of f32 elements in each per-token scratch vector
/// (`DIM`, `HIDDEN`, `HEADS * KV_DIM`, `CTX` or `VOCAB`). 256 elements =
/// 1 KiB per vector; the WASM default needs at most `VOCAB = 256`.
pub const NANO_MAX_SCRATCH: usize = 1 << 8;

/// Raw byte capacity allocated per K/V cache. Large enough for either the
/// f32 representation (`NANO_MAX_KV * 4`) or the packed Q8_0 representation.
const KV_RAW_BYTES: usize = NANO_MAX_KV * 4;

/// Number of values in one quantized block.
const Q_BLOCK: usize = 32;
/// Byte size of one packed Q8_0 block.
const Q8_BLOCK_BYTES: usize = 34;

/// Byte footprint of one K/V cache in the active format.
const fn kv_cache_bytes(quantized: bool) -> usize {
    if quantized {
        ((NANO_MAX_KV + Q_BLOCK - 1) / Q_BLOCK) * Q8_BLOCK_BYTES
    } else {
        NANO_MAX_KV * core::mem::size_of::<f32>()
    }
}

/// A resolved tensor inside the GGUF byte buffer.
///
/// `ptr` points directly into the caller-owned GGUF bytes (see the crate
/// level lifetime contract). Descriptors are stored inline in fixed arrays.
#[derive(Clone, Copy)]
pub(crate) struct TensorDesc {
    pub(crate) name: [u8; 40],
    pub(crate) name_len: usize,
    pub(crate) ptr: *const u8,
    pub(crate) offset: usize,
    pub(crate) byte_len: usize,
    pub(crate) elements: usize,
    pub(crate) typ: u32,
    pub(crate) present: bool,
}

impl TensorDesc {
    pub(crate) const EMPTY: Self = Self {
        name: [0u8; 40],
        name_len: 0,
        ptr: core::ptr::null(),
        offset: 0,
        byte_len: 0,
        elements: 0,
        typ: 0,
        present: false,
    };
}

/// One direct-mapped row-cache slot: the most recently dequantized row for a
/// given `(ptr, row)` pair, stored as `f32` values ready for a dot product.
#[derive(Clone, Copy)]
struct RowCacheEntry {
    ptr: usize,
    row: usize,
    len: usize,
    valid: bool,
    data: [f32; NANO_MAX_SCRATCH],
}

impl RowCacheEntry {
    const EMPTY: Self = Self {
        ptr: 0,
        row: 0,
        len: 0,
        valid: false,
        data: [0.0; NANO_MAX_SCRATCH],
    };
}

/// Tiny direct-mapped cache of dequantized weight rows.
///
/// Keyed by the tensor descriptor's data pointer plus the row index. A slot
/// is reused only when both match (and the row length is unchanged), so a
/// new model can never alias stale rows even before an explicit reset.
pub(crate) struct RowCache {
    slots: [RowCacheEntry; ROW_CACHE_SLOTS],
}

const ROW_CACHE_SLOTS: usize = 8;

impl RowCache {
    const fn new() -> Self {
        Self {
            slots: [RowCacheEntry::EMPTY; ROW_CACHE_SLOTS],
        }
    }

    fn clear(&mut self) {
        for s in self.slots.iter_mut() {
            s.valid = false;
        }
    }

    /// Ensure `desc`'s row `row` (of `n` elements) is dequantized into a slot,
    /// returning the slot index. Reuses a live slot on a key hit.
    fn fill_slot(&mut self, desc: &TensorDesc, row: usize, n: usize) -> NanoResult<usize> {
        if desc.ptr.is_null() {
            return Err(NanoError::ModelNotLoaded);
        }
        if n > NANO_MAX_SCRATCH {
            return Err(NanoError::BufferTooSmall);
        }
        let key = desc.ptr as usize;
        // Mix the pointer and row so nearby rows/tensors spread across slots.
        let slot = (key ^ key.rotate_left(11) ^ row.wrapping_mul(0x9e37_79b9)) % ROW_CACHE_SLOTS;
        let start = row.checked_mul(n).ok_or(NanoError::BufferTooSmall)?;

        let miss = {
            let e = &self.slots[slot];
            !e.valid || e.ptr != key || e.row != row || e.len != n
        };
        if miss {
            let e = &mut self.slots[slot];
            // SAFETY: `ptr`/`byte_len` come from a validated descriptor; the
            // caller keeps the GGUF buffer alive/immutable (crate contract).
            let src = unsafe { core::slice::from_raw_parts(desc.ptr, desc.byte_len) };
            quant::dequant_slice(desc.typ, src, start, &mut e.data[..n])?;
            e.ptr = key;
            e.row = row;
            e.len = n;
            e.valid = true;
        }
        Ok(slot)
    }

    /// Dot a dequantized weight row with `x`, using the scratch cache.
    fn row_dot(&mut self, desc: &TensorDesc, row: usize, x: &[f32]) -> NanoResult<f32> {
        let slot = self.fill_slot(desc, row, x.len())?;
        Ok(math::dot_f32(&self.slots[slot].data[..x.len()], x))
    }

    /// Copy a dequantized weight row into `dst`, using the scratch cache.
    fn row_into(&mut self, desc: &TensorDesc, row: usize, dst: &mut [f32]) -> NanoResult<()> {
        let slot = self.fill_slot(desc, row, dst.len())?;
        dst.copy_from_slice(&self.slots[slot].data[..dst.len()]);
        Ok(())
    }
}

const LAYER_SUFFIXES: [&[u8]; 9] = [
    b"attn_norm",
    b"attn_q",
    b"attn_k",
    b"attn_v",
    b"attn_output",
    b"ffn_norm",
    b"ffn_gate",
    b"ffn_up",
    b"ffn_down",
];

/// Build `blk.<layer>.<suffix>.weight` into a stack buffer.
pub(crate) fn blk_name(layer: usize, suffix: &[u8], buf: &mut [u8; 40]) -> usize {
    let mut p = 0;
    for &b in b"blk." {
        buf[p] = b;
        p += 1;
    }
    if layer == 0 {
        buf[p] = b'0';
        p += 1;
    } else {
        let mut tmp = [0u8; 20];
        let mut n = 0;
        let mut v = layer;
        while v > 0 {
            tmp[n] = b'0' + (v % 10) as u8;
            n += 1;
            v /= 10;
        }
        while n > 0 {
            n -= 1;
            buf[p] = tmp[n];
            p += 1;
        }
    }
    buf[p] = b'.';
    p += 1;
    for &b in suffix {
        buf[p] = b;
        p += 1;
    }
    for &b in b".weight" {
        buf[p] = b;
        p += 1;
    }
    p
}

/// Resolve a tensor name to its descriptor slot.
pub(crate) fn slot_for_name<const LAYERS: usize>(name: &[u8]) -> Option<usize> {
    if name == b"token_embd.weight" {
        return Some(0);
    }
    let mut buf = [0u8; 40];
    let mut slot = 1;
    let mut layer = 0;
    while layer < LAYERS {
        let mut i = 0;
        while i < LAYER_SUFFIXES.len() {
            let n = blk_name(layer, LAYER_SUFFIXES[i], &mut buf);
            if name == &buf[..n] {
                return Some(slot + i);
            }
            i += 1;
        }
        slot += LAYER_SUFFIXES.len();
        layer += 1;
    }
    if name == b"output_norm.weight" {
        return Some(1 + 9 * LAYERS);
    }
    if name == b"output.weight" {
        return Some(2 + 9 * LAYERS);
    }
    None
}

/// Expected element count of a required tensor for the generic geometry.
/// This is a plain runtime function (no const operations on generics).
pub(crate) fn expected_elements<
    const DIM: usize,
    const HIDDEN: usize,
    const LAYERS: usize,
    const HEADS: usize,
    const KV_DIM: usize,
    const VOCAB: usize,
>(
    slot: usize,
) -> Option<usize> {
    let attn_out = HEADS.checked_mul(KV_DIM)?;
    if slot == 0 {
        return VOCAB.checked_mul(DIM);
    }
    if slot == 1 + 9 * LAYERS {
        return Some(DIM);
    }
    if slot == 2 + 9 * LAYERS {
        return VOCAB.checked_mul(DIM);
    }
    let local = slot.checked_sub(1)?;
    if local >= 9 * LAYERS {
        return None;
    }
    match local % 9 {
        0 | 5 => Some(DIM),
        1 | 2 | 3 => attn_out.checked_mul(DIM),
        4 => DIM.checked_mul(attn_out),
        6 | 7 => HIDDEN.checked_mul(DIM),
        8 => DIM.checked_mul(HIDDEN),
        _ => None,
    }
}

/// Load `dst.len()` f32 values for the named tensor.
pub(crate) fn read_f32_into(descs: &[TensorDesc], name: &[u8], dst: &mut [f32]) -> NanoResult<()> {
    for d in descs.iter() {
        if !d.present || d.name_len != name.len() {
            continue;
        }
        if &d.name[..d.name_len] != name {
            continue;
        }
        if d.elements != dst.len() {
            return Err(NanoError::ShapeMismatch);
        }
        if d.ptr.is_null() {
            return Err(NanoError::ModelNotLoaded);
        }
        // SAFETY: pointer is into the caller's GGUF buffer which must remain
        // alive/immutable for the lifetime of the engine (crate contract).
        let src = unsafe { core::slice::from_raw_parts(d.ptr, d.byte_len) };
        return quant::dequant_into(d.typ, src, dst);
    }
    Err(NanoError::MissingTensor)
}

/// Root-mean-square normalization: `out[i] = w[i] * scale * x[i]`.
fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32]) {
    let n = x.len();
    let mut ss = 0.0_f32;
    let mut i = 0;
    while i < n {
        ss += x[i] * x[i];
        i += 1;
    }
    let scale = math::rsqrt(ss / (n as f32) + 1e-5);
    i = 0;
    while i < n {
        out[i] = w[i] * (scale * x[i]);
        i += 1;
    }
}

/// In-place RoPE over a buffer of `HEADS * KV_DIM` values.
fn rope<const KV_DIM: usize>(buf: &mut [f32], pos: usize) {
    let ln_theta = 9.210340371976184_f32; // ln(10000)
    let heads = buf.len() / KV_DIM;
    let mut h = 0;
    while h < heads {
        let base = h * KV_DIM;
        let mut d = 0;
        while d + 1 < KV_DIM {
            let freq = math::exp_approx(-ln_theta * (d as f32) / (KV_DIM as f32));
            let angle = (pos as f32) * freq;
            let (s, c) = math::sin_cos_approx(angle);
            let x0 = buf[base + d];
            let x1 = buf[base + d + 1];
            buf[base + d] = x0 * c - x1 * s;
            buf[base + d + 1] = x0 * s + x1 * c;
            d += 2;
        }
        h += 1;
    }
}

// ---- KV cache format helpers ------------------------------------------------

#[inline]
fn kv_f32_get(buf: &[u8], idx: usize) -> f32 {
    let o = idx * 4;
    f32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

#[inline]
fn kv_f32_set(buf: &mut [u8], idx: usize, v: f32) {
    let o = idx * 4;
    buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

/// Read a row of values from a packed Q8_0 KV buffer into `dst`.
fn kv_q8_load_row(buf: &[u8], base: usize, dst: &mut [f32]) {
    let mut j = 0;
    while j < dst.len() {
        let idx = base + j;
        let off = (idx / Q_BLOCK) * Q8_BLOCK_BYTES;
        let mut block = [0u8; Q8_BLOCK_BYTES];
        block.copy_from_slice(&buf[off..off + Q8_BLOCK_BYTES]);
        let mut tmp = [0f32; Q_BLOCK];
        quant::dequant_q8_0_block(&block, &mut tmp);
        let within = idx % Q_BLOCK;
        let mut k = 0;
        while k < Q_BLOCK && j < dst.len() {
            dst[j] = tmp[within + k];
            j += 1;
            k += 1;
        }
    }
}

/// Store a row of values into a packed Q8_0 KV buffer. Blocks that overlap
/// the row are dequantized, overlaid with the new values, then re-quantized,
/// so partial blocks (e.g. `KV_DIM = 2`) do not clobber neighbours.
fn kv_q8_store_row(buf: &mut [u8], base: usize, src: &[f32]) {
    let mut j = 0;
    while j < src.len() {
        let idx = base + j;
        let off = (idx / Q_BLOCK) * Q8_BLOCK_BYTES;
        let mut block = [0u8; Q8_BLOCK_BYTES];
        block.copy_from_slice(&buf[off..off + Q8_BLOCK_BYTES]);
        let mut tmp = [0f32; Q_BLOCK];
        quant::dequant_q8_0_block(&block, &mut tmp);
        let within = idx % Q_BLOCK;
        let mut k = 0;
        while k < Q_BLOCK && j < src.len() {
            tmp[within + k] = src[j];
            j += 1;
            k += 1;
        }
        quant::quantize_q8_0_block(&tmp, &mut block);
        buf[off..off + Q8_BLOCK_BYTES].copy_from_slice(&block);
    }
}

/// Fixed-capacity, fixed-shape GGUF inference engine.
///
/// Geometry is fixed by the const generics:
///
/// - `DIM`: embedding / output width
/// - `HIDDEN`: FFN intermediate width
/// - `LAYERS`: transformer block count
/// - `HEADS`: attention heads
/// - `KV_DIM`: per-head key/value dimension (`HEADS * KV_DIM` = `DIM`)
/// - `VOCAB`: vocabulary size
/// - `CTX`: maximum context length
///
/// All state is inline in fixed-capacity arrays; the generics are validated
/// against those capacities at load time.
pub struct NanoEngine<
    const DIM: usize,
    const HIDDEN: usize,
    const LAYERS: usize,
    const HEADS: usize,
    const KV_DIM: usize,
    const VOCAB: usize,
    const CTX: usize,
> {
    pub(crate) descs: [TensorDesc; NANO_MAX_DESCS],
    pub(crate) desc_count: usize,
    pub(crate) eos_id: u32,
    pub(crate) alignment: usize,
    pub(crate) loaded: bool,

    // Shared KV cache: HEADS x CTX x KV_DIM, reused across all layers.
    // Raw bytes hold either f32 values or packed Q8_0 blocks, selected by
    // `kv_quantized`.
    pub(crate) k_cache: [u8; KV_RAW_BYTES],
    pub(crate) v_cache: [u8; KV_RAW_BYTES],
    pub(crate) kv_len: usize,
    pub(crate) kv_quantized: bool,

    // Per-token scratch vectors (only the first DIM/HIDDEN/... entries are
    // active; the rest are unused capacity).
    pub(crate) x: [f32; NANO_MAX_SCRATCH],
    pub(crate) xb: [f32; NANO_MAX_SCRATCH],
    pub(crate) xb2: [f32; NANO_MAX_SCRATCH],
    pub(crate) hb: [f32; NANO_MAX_SCRATCH],
    pub(crate) hb2: [f32; NANO_MAX_SCRATCH],
    pub(crate) q: [f32; NANO_MAX_SCRATCH],
    pub(crate) k: [f32; NANO_MAX_SCRATCH],
    pub(crate) v: [f32; NANO_MAX_SCRATCH],
    pub(crate) att: [f32; NANO_MAX_SCRATCH],
    pub(crate) logits: [f32; NANO_MAX_SCRATCH],

    // Reusable dequantization workspace for the small normalization vectors.
    pub(crate) wbuf: [f32; NANO_MAX_WEIGHTS],

    // Direct-mapped cache of dequantized weight rows for matvec loops.
    pub(crate) row_cache: RowCache,
}

/// Instance view of the active KV-cache footprint.
///
/// This trait exists so that `engine.kv_bytes()` (dot syntax) reports the
/// *active* footprint including runtime changes made with
/// [`NanoEngine::set_kv_quantized`], while the associated function
/// `NanoEngine::kv_bytes()` (used by `novium-nano-host` / WASM) keeps its
/// original zero-argument, f32-capacity meaning.
pub trait KvBytes {
    /// Bytes currently used by the K + V cache.
    fn kv_bytes(&self) -> usize;
}

impl<
        const DIM: usize,
        const HIDDEN: usize,
        const LAYERS: usize,
        const HEADS: usize,
        const KV_DIM: usize,
        const VOCAB: usize,
        const CTX: usize,
    > KvBytes for NanoEngine<DIM, HIDDEN, LAYERS, HEADS, KV_DIM, VOCAB, CTX>
{
    fn kv_bytes(&self) -> usize {
        2 * kv_cache_bytes(self.kv_quantized)
    }
}

impl<
        const DIM: usize,
        const HIDDEN: usize,
        const LAYERS: usize,
        const HEADS: usize,
        const KV_DIM: usize,
        const VOCAB: usize,
        const CTX: usize,
    > NanoEngine<DIM, HIDDEN, LAYERS, HEADS, KV_DIM, VOCAB, CTX>
{
    /// Create an empty, unloaded engine. This is a `const fn`, so the engine
    /// can be placed in a `static`.
    pub const fn new() -> Self {
        Self {
            descs: [TensorDesc::EMPTY; NANO_MAX_DESCS],
            desc_count: 0,
            eos_id: u32::MAX,
            alignment: 32,
            loaded: false,
            k_cache: [0u8; KV_RAW_BYTES],
            v_cache: [0u8; KV_RAW_BYTES],
            kv_len: 0,
            kv_quantized: false,
            x: [0.0; NANO_MAX_SCRATCH],
            xb: [0.0; NANO_MAX_SCRATCH],
            xb2: [0.0; NANO_MAX_SCRATCH],
            hb: [0.0; NANO_MAX_SCRATCH],
            hb2: [0.0; NANO_MAX_SCRATCH],
            q: [0.0; NANO_MAX_SCRATCH],
            k: [0.0; NANO_MAX_SCRATCH],
            v: [0.0; NANO_MAX_SCRATCH],
            att: [0.0; NANO_MAX_SCRATCH],
            logits: [0.0; NANO_MAX_SCRATCH],
            wbuf: [0.0; NANO_MAX_WEIGHTS],
            row_cache: RowCache::new(),
        }
    }

    /// Size in bytes of the fixed, unquantized K + V cache allocation.
    ///
    /// This is the zero-argument form kept for `novium-nano-host` and the
    /// WASM FFI. For the *active* footprint (which shrinks when quantization
    /// is enabled) use [`NanoEngine::kv_bytes_active`] or the [`KvBytes`]
    /// trait method `engine.kv_bytes()`.
    pub const fn kv_bytes() -> usize {
        2 * kv_cache_bytes(false)
    }

    /// Size in bytes of the currently active K + V cache.
    pub fn kv_bytes_active(&self) -> usize {
        2 * kv_cache_bytes(self.kv_quantized)
    }

    /// Size in bytes of the fixed dequantized-weight workspace.
    pub const fn weights_bytes() -> usize {
        NANO_MAX_WEIGHTS * core::mem::size_of::<f32>()
    }

    /// Enable or disable packed Q8_0 storage for the K/V cache.
    ///
    /// f32 (the default) is retained for maximum numerical fidelity; Q8_0
    /// cuts the KV footprint to roughly a quarter at a small accuracy cost.
    /// Changing the format clears the cache, so call this before inference
    /// (it is safe to call at any time, but in-progress KV state is lost).
    pub fn set_kv_quantized(&mut self, enabled: bool) {
        if self.kv_quantized != enabled {
            self.kv_quantized = enabled;
            // Cache bytes are meaningless after a format switch.
            for b in self.k_cache.iter_mut() {
                *b = 0;
            }
            for b in self.v_cache.iter_mut() {
                *b = 0;
            }
            self.kv_len = 0;
        }
    }

    /// Verify that the generic geometry fits the fixed inline capacities.
    fn validate_geometry() -> NanoResult<()> {
        if DIM == 0
            || HIDDEN == 0
            || LAYERS == 0
            || HEADS == 0
            || KV_DIM == 0
            || VOCAB == 0
            || CTX == 0
        {
            return Err(NanoError::ShapeMismatch);
        }
        if KV_DIM % 2 != 0 {
            return Err(NanoError::ShapeMismatch);
        }
        let desc_need = 9usize
            .checked_mul(LAYERS)
            .and_then(|v| v.checked_add(3))
            .ok_or(NanoError::ShapeMismatch)?;
        if desc_need > NANO_MAX_DESCS {
            return Err(NanoError::BufferTooSmall);
        }
        if DIM > NANO_MAX_SCRATCH
            || HIDDEN > NANO_MAX_SCRATCH
            || VOCAB > NANO_MAX_SCRATCH
            || CTX > NANO_MAX_SCRATCH
        {
            return Err(NanoError::BufferTooSmall);
        }
        let attn_out = HEADS.checked_mul(KV_DIM).ok_or(NanoError::ShapeMismatch)?;
        if attn_out > NANO_MAX_SCRATCH {
            return Err(NanoError::BufferTooSmall);
        }
        let kv_elems = attn_out.checked_mul(CTX).ok_or(NanoError::ShapeMismatch)?;
        if kv_elems > NANO_MAX_KV {
            return Err(NanoError::BufferTooSmall);
        }

        let mut max_w = VOCAB.checked_mul(DIM).ok_or(NanoError::ShapeMismatch)?;
        let mut grow = |v: usize| -> NanoResult<()> {
            if v > max_w {
                max_w = v;
            }
            Ok(())
        };
        grow(HIDDEN.checked_mul(DIM).ok_or(NanoError::ShapeMismatch)?)?;
        grow(DIM.checked_mul(HIDDEN).ok_or(NanoError::ShapeMismatch)?)?;
        grow(attn_out.checked_mul(DIM).ok_or(NanoError::ShapeMismatch)?)?;
        grow(DIM.checked_mul(attn_out).ok_or(NanoError::ShapeMismatch)?)?;
        if max_w > NANO_MAX_WEIGHTS {
            return Err(NanoError::BufferTooSmall);
        }
        Ok(())
    }

    /// Clear the KV cache, the position counter and the dequantized-row cache.
    pub fn reset(&mut self) {
        for b in self.k_cache.iter_mut() {
            *b = 0;
        }
        for b in self.v_cache.iter_mut() {
            *b = 0;
        }
        self.kv_len = 0;
        // Row entries describe one decode step's dequantization work; they
        // are always invalidated here (and therefore on load(), which resets).
        self.row_cache.clear();
    }

    /// Load a GGUF byte buffer into the engine. See the module-level docs
    /// for the required backing-buffer lifetime.
    pub fn load(&mut self, gguf_bytes: &[u8]) -> NanoResult<()> {
        Self::validate_geometry()?;
        self.load_into(gguf_bytes)
    }

    /// Copy descriptor `name` out of the table (descriptors are `Copy`).
    fn get_desc(&self, name: &[u8]) -> NanoResult<TensorDesc> {
        for &d in self.descs.iter() {
            if d.present && d.name_len == name.len() && &d.name[..d.name_len] == name {
                return Ok(d);
            }
        }
        Err(NanoError::MissingTensor)
    }

    /// Matrix-vector product `out[o] = sum_i w[o, i] * x[i]` where each weight
    /// row is dequantized on demand (and reused) through the scratch cache.
    fn matvec(
        cache: &mut RowCache,
        desc: &TensorDesc,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> NanoResult<()> {
        let xi = &x[..cols];
        for (r, o) in out.iter_mut().enumerate() {
            *o = cache.row_dot(desc, r, xi)?;
        }
        Ok(())
    }

    /// Copy the embedding row for `token` into `self.x`.
    fn embed(&mut self, token: u32) -> NanoResult<()> {
        let idx = token as usize;
        if idx >= VOCAB {
            return Err(NanoError::InvalidToken);
        }
        let d = self.get_desc(b"token_embd.weight")?;
        self.row_cache.row_into(&d, idx, &mut self.x[..DIM])?;
        Ok(())
    }

    /// Store one head's K and V rows at the current position into the cache.
    fn kv_store_head(
        k_cache: &mut [u8],
        v_cache: &mut [u8],
        quantized: bool,
        head: usize,
        row: usize,
        k: &[f32],
        v: &[f32],
    ) {
        let base = head * CTX * KV_DIM + row;
        if quantized {
            kv_q8_store_row(k_cache, base, k);
            kv_q8_store_row(v_cache, base, v);
        } else {
            for (j, &val) in k.iter().enumerate() {
                kv_f32_set(k_cache, base + j, val);
            }
            for (j, &val) in v.iter().enumerate() {
                kv_f32_set(v_cache, base + j, val);
            }
        }
    }

    /// Load one head's cached K row at `t` into `dst`.
    fn kv_load_k(k_cache: &[u8], quantized: bool, head: usize, t: usize, dst: &mut [f32]) {
        let base = head * CTX * KV_DIM + t * KV_DIM;
        if quantized {
            kv_q8_load_row(k_cache, base, dst);
        } else {
            for (j, d) in dst.iter_mut().enumerate() {
                *d = kv_f32_get(k_cache, base + j);
            }
        }
    }

    /// Accumulate `a * V[t]` for one head into `acc`.
    fn kv_accum_v(v_cache: &[u8], quantized: bool, head: usize, t: usize, a: f32, acc: &mut [f32]) {
        let base = head * CTX * KV_DIM + t * KV_DIM;
        if quantized {
            let mut row = [0f32; NANO_MAX_SCRATCH];
            let n = acc.len();
            kv_q8_load_row(v_cache, base, &mut row[..n]);
            for (d, &val) in acc.iter_mut().zip(row[..n].iter()) {
                *d += a * val;
            }
        } else {
            for (j, d) in acc.iter_mut().enumerate() {
                *d += a * kv_f32_get(v_cache, base + j);
            }
        }
    }

    /// Run one transformer block (index `layer`) on `self.x`.
    fn layer_forward(&mut self, layer: usize) -> NanoResult<()> {
        let attn_out = HEADS * KV_DIM;
        let pos = self.kv_len;
        let mut name = [0u8; 40];

        // --- Attention pre-norm ---
        let n = blk_name(layer, b"attn_norm", &mut name);
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..DIM])?;
        rmsnorm(&mut self.xb[..DIM], &self.x[..DIM], &self.wbuf[..DIM]);

        // --- Q / K / V projections ---
        let n = blk_name(layer, b"attn_q", &mut name);
        let dq = self.get_desc(&name[..n])?;
        Self::matvec(
            &mut self.row_cache,
            &dq,
            DIM,
            &self.xb[..DIM],
            &mut self.q[..attn_out],
        )?;

        let n = blk_name(layer, b"attn_k", &mut name);
        let dk = self.get_desc(&name[..n])?;
        Self::matvec(
            &mut self.row_cache,
            &dk,
            DIM,
            &self.xb[..DIM],
            &mut self.k[..attn_out],
        )?;

        rope::<KV_DIM>(&mut self.q[..attn_out], pos);
        rope::<KV_DIM>(&mut self.k[..attn_out], pos);

        let n = blk_name(layer, b"attn_v", &mut name);
        let dv = self.get_desc(&name[..n])?;
        Self::matvec(
            &mut self.row_cache,
            &dv,
            DIM,
            &self.xb[..DIM],
            &mut self.v[..attn_out],
        )?;

        // Store K and V at this position in the shared cache.
        let row = pos;
        let mut h = 0;
        while h < HEADS {
            Self::kv_store_head(
                &mut self.k_cache,
                &mut self.v_cache,
                self.kv_quantized,
                h,
                row,
                &self.k[h * KV_DIM..(h + 1) * KV_DIM],
                &self.v[h * KV_DIM..(h + 1) * KV_DIM],
            );
            h += 1;
        }

        // --- Causal attention over every cached position (0..=pos) ---
        let scale = math::rsqrt(KV_DIM as f32);
        let mut head = 0;
        while head < HEADS {
            let qbase = head * KV_DIM;
            let mut t = 0;
            while t <= pos {
                // Reuse k/v scratch as the per-position cache read buffer:
                // the current position's k/v were already stored above.
                Self::kv_load_k(
                    &self.k_cache,
                    self.kv_quantized,
                    head,
                    t,
                    &mut self.k[..KV_DIM],
                );
                let mut s = 0.0_f32;
                let mut d = 0;
                while d < KV_DIM {
                    s += self.q[qbase + d] * self.k[d];
                    d += 1;
                }
                self.att[t] = s * scale;
                t += 1;
            }
            math::softmax_inplace(&mut self.att[..t]);

            let mut d = 0;
            while d < KV_DIM {
                self.xb[qbase + d] = 0.0;
                d += 1;
            }
            let mut t = 0;
            while t <= pos {
                let a = self.att[t];
                Self::kv_accum_v(
                    &self.v_cache,
                    self.kv_quantized,
                    head,
                    t,
                    a,
                    &mut self.xb[qbase..qbase + KV_DIM],
                );
                t += 1;
            }
            head += 1;
        }

        // --- Attention output projection + residual ---
        let n = blk_name(layer, b"attn_output", &mut name);
        let dout = self.get_desc(&name[..n])?;
        Self::matvec(
            &mut self.row_cache,
            &dout,
            attn_out,
            &self.xb[..attn_out],
            &mut self.xb2[..DIM],
        )?;
        let mut i = 0;
        while i < DIM {
            self.x[i] += self.xb2[i];
            i += 1;
        }

        // --- FFN pre-norm ---
        let n = blk_name(layer, b"ffn_norm", &mut name);
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..DIM])?;
        rmsnorm(&mut self.xb[..DIM], &self.x[..DIM], &self.wbuf[..DIM]);

        // --- SwiGLU FFN ---
        let n = blk_name(layer, b"ffn_gate", &mut name);
        let dg = self.get_desc(&name[..n])?;
        Self::matvec(
            &mut self.row_cache,
            &dg,
            DIM,
            &self.xb[..DIM],
            &mut self.hb[..HIDDEN],
        )?;

        let n = blk_name(layer, b"ffn_up", &mut name);
        let du = self.get_desc(&name[..n])?;
        Self::matvec(
            &mut self.row_cache,
            &du,
            DIM,
            &self.xb[..DIM],
            &mut self.hb2[..HIDDEN],
        )?;

        let mut i = 0;
        while i < HIDDEN {
            let a = self.hb[i];
            let silu = a / (1.0 + math::exp_approx(-a));
            self.hb[i] = silu * self.hb2[i];
            i += 1;
        }

        let n = blk_name(layer, b"ffn_down", &mut name);
        let dd = self.get_desc(&name[..n])?;
        Self::matvec(
            &mut self.row_cache,
            &dd,
            HIDDEN,
            &self.hb[..HIDDEN],
            &mut self.xb2[..DIM],
        )?;
        i = 0;
        while i < DIM {
            self.x[i] += self.xb2[i];
            i += 1;
        }

        Ok(())
    }

    /// Run all layers for the token currently in `self.x`, advancing the KV
    /// cache by one position.
    fn forward_all(&mut self) -> NanoResult<()> {
        if self.kv_len >= CTX {
            return Err(NanoError::ContextTooLarge);
        }
        let mut layer = 0;
        while layer < LAYERS {
            self.layer_forward(layer)?;
            layer += 1;
        }
        self.kv_len += 1;
        Ok(())
    }

    /// Final norm + output projection + greedy argmax over `self.x`.
    fn sample_from_x(&mut self) -> NanoResult<u32> {
        read_f32_into(&self.descs, b"output_norm.weight", &mut self.wbuf[..DIM])?;
        rmsnorm(&mut self.xb[..DIM], &self.x[..DIM], &self.wbuf[..DIM]);

        let d = self.get_desc(b"output.weight")?;
        Self::matvec(
            &mut self.row_cache,
            &d,
            DIM,
            &self.xb[..DIM],
            &mut self.logits[..VOCAB],
        )?;

        let mut best = 0usize;
        let mut best_v = self.logits[0];
        let mut i = 1;
        while i < VOCAB {
            if self.logits[i] > best_v {
                best_v = self.logits[i];
                best = i;
            }
            i += 1;
        }
        Ok(best as u32)
    }

    /// Embed the prompt, run inference, and greedily sample up to
    /// `max_tokens` new token ids into `out`.
    ///
    /// Returns the number of ids actually written. Writes are bounded by
    /// `max_tokens`, `out.len()` and the remaining context length, so `out`
    /// is never written out of bounds. Generation stops early on EOS.
    pub fn infer(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        out: &mut [u32],
    ) -> NanoResult<usize> {
        if !self.loaded {
            return Err(NanoError::ModelNotLoaded);
        }
        if prompt.is_empty() {
            return Err(NanoError::InvalidToken);
        }
        if prompt.len() > CTX {
            return Err(NanoError::ContextTooLarge);
        }

        self.reset();

        let budget = CTX - prompt.len();
        let mut limit = if max_tokens < out.len() {
            max_tokens
        } else {
            out.len()
        };
        if limit > budget {
            limit = budget;
        }

        self.embed(prompt[0])?;
        let mut i = 1;
        while i < prompt.len() {
            self.forward_all()?;
            self.embed(prompt[i])?;
            i += 1;
        }
        self.forward_all()?;

        let mut count = 0usize;
        while count < limit {
            let id = self.sample_from_x()?;
            if id == self.eos_id {
                break;
            }
            out[count] = id;
            count += 1;
            if count >= limit {
                break;
            }
            self.embed(id)?;
            self.forward_all()?;
        }

        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KvBytes;
    use std::vec::Vec;

    type Tiny = NanoEngine<2, 4, 1, 1, 2, 4, 8>;

    fn put_u32(v: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn put_u64(v: u64, out: &mut Vec<u8>) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn put_str(s: &[u8], out: &mut Vec<u8>) {
        put_u64(s.len() as u64, out);
        out.extend_from_slice(s);
    }

    fn put_f32(v: f32, out: &mut Vec<u8>) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    /// Build a tiny all-F32 GGUF v3 model matching `Tiny`'s geometry.
    fn build_gguf() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        put_u32(3, &mut b);
        put_u64(12, &mut b);
        put_u64(1, &mut b);
        put_str(b"general.alignment", &mut b);
        put_u32(4, &mut b);
        put_u32(16, &mut b);

        let tensors: [(&[u8], usize); 12] = [
            (b"token_embd.weight", 8),
            (b"blk.0.attn_norm.weight", 2),
            (b"blk.0.attn_q.weight", 4),
            (b"blk.0.attn_k.weight", 4),
            (b"blk.0.attn_v.weight", 4),
            (b"blk.0.attn_output.weight", 4),
            (b"blk.0.ffn_norm.weight", 2),
            (b"blk.0.ffn_gate.weight", 8),
            (b"blk.0.ffn_up.weight", 8),
            (b"blk.0.ffn_down.weight", 8),
            (b"output_norm.weight", 2),
            (b"output.weight", 8),
        ];

        let mut data_off = 0usize;
        for &(name, elems) in tensors.iter() {
            put_str(name, &mut b);
            put_u32(1, &mut b);
            put_u32(elems as u32, &mut b);
            put_u32(0, &mut b);
            put_u64(data_off as u64, &mut b);
            data_off += elems * 4;
        }

        while b.len() % 16 != 0 {
            b.push(0);
        }

        let mut idx = 0usize;
        for &(_, elems) in tensors.iter() {
            for _ in 0..elems {
                let v = ((idx % 7) as f32 - 3.0) * 0.1;
                put_f32(v, &mut b);
                idx += 1;
            }
        }
        b
    }

    /// Build a valid all-F32 GGUF v3 model for an arbitrary geometry using
    /// the engine's own element-count rules.
    fn build_gguf_for<
        const DIM: usize,
        const HIDDEN: usize,
        const LAYERS: usize,
        const HEADS: usize,
        const KV_DIM: usize,
        const VOCAB: usize,
        const CTX: usize,
    >() -> Vec<u8> {
        let expected = 9 * LAYERS + 3;
        let mut tensors: Vec<(Vec<u8>, usize)> = Vec::with_capacity(expected);
        let mut slot = 0;
        while slot < expected {
            let name: Vec<u8> = if slot == 0 {
                b"token_embd.weight".to_vec()
            } else if slot == expected - 2 {
                b"output_norm.weight".to_vec()
            } else if slot == expected - 1 {
                b"output.weight".to_vec()
            } else {
                let local = slot - 1;
                let layer = local / 9;
                let mut nb = [0u8; 40];
                let n = blk_name(layer, LAYER_SUFFIXES[local % 9], &mut nb);
                nb[..n].to_vec()
            };
            let elems =
                expected_elements::<DIM, HIDDEN, LAYERS, HEADS, KV_DIM, VOCAB>(slot).unwrap();
            tensors.push((name, elems));
            slot += 1;
        }

        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        put_u32(3, &mut b);
        put_u64(expected as u64, &mut b);
        put_u64(1, &mut b);
        put_str(b"general.alignment", &mut b);
        put_u32(4, &mut b);
        put_u32(16, &mut b);

        let mut data_off = 0usize;
        for (name, elems) in tensors.iter() {
            put_str(name, &mut b);
            put_u32(1, &mut b);
            put_u32(*elems as u32, &mut b);
            put_u32(0, &mut b);
            put_u64(data_off as u64, &mut b);
            data_off += elems * 4;
        }
        while b.len() % 16 != 0 {
            b.push(0);
        }
        let mut idx = 0usize;
        for (_, elems) in tensors.iter() {
            for _ in 0..*elems {
                let v = ((idx % 7) as f32 - 3.0) * 0.1;
                put_f32(v, &mut b);
                idx += 1;
            }
        }
        b
    }

    #[test]
    fn wasm_default_geometry_still_loads_at_reduced_capacities() {
        // The WASM default (64/128/1/1/64/256/64) must remain valid after
        // shrinking NANO_MAX_WEIGHTS and NANO_MAX_SCRATCH.
        type Wasm = NanoEngine<64, 128, 1, 1, 64, 256, 64>;
        let model = build_gguf_for::<64, 128, 1, 1, 64, 256, 64>();
        let mut engine = Wasm::new();
        assert_eq!(engine.load(&model), Ok(()));
        assert_eq!(Wasm::kv_bytes(), 2 * NANO_MAX_KV * 4);
        assert!(Wasm::weights_bytes() < 1 << 20);
    }

    #[test]
    fn quant_q4_0_known_values() {
        let mut block = [0u8; 18];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 0xf8;
        let mut out = [0f32; 32];
        quant::dequant_q4_0_block(&block, &mut out);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 7.0);
    }

    #[test]
    fn quant_q8_0_known_values() {
        let mut block = [0u8; 34];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 3;
        block[3] = 0xfc;
        let mut out = [0f32; 32];
        quant::dequant_q8_0_block(&block, &mut out);
        assert_eq!(out[0], 3.0);
        assert_eq!(out[1], -4.0);
    }

    #[test]
    fn quantize_roundtrip_error_below_1e_2() {
        // Deterministic values spanning [-1, 1]; Q8_0 has <= ~1/127 step.
        let mut src = [0f32; 32];
        let mut i = 0;
        while i < 32 {
            src[i] = (((i * 37) % 101) as f32 / 100.0) * 2.0 - 1.0;
            i += 1;
        }
        let mut block = [0u8; 34];
        quant::quantize_q8_0_block(&src, &mut block);
        let mut out = [0f32; 32];
        quant::dequant_q8_0_block(&block, &mut out);
        let mut worst = 0.0_f32;
        i = 0;
        while i < 32 {
            let e = (out[i] - src[i]).abs();
            if e > worst {
                worst = e;
            }
            i += 1;
        }
        assert!(worst < 1e-2, "roundtrip error {worst} too large");
    }

    #[test]
    fn math_approximations() {
        assert!((math::rsqrt(4.0) - 0.5).abs() < 1e-2);
        assert!((math::rsqrt(1.0) - 1.0).abs() < 1e-2);
        assert!((math::exp_approx(0.0) - 1.0).abs() < 1e-2);
        assert!((math::exp_approx(1.0) - std::f32::consts::E).abs() < 1e-2);
        let mut xs = [1.0f32, 2.0, 3.0];
        math::softmax_inplace(&mut xs);
        let sum: f32 = xs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        assert!(xs[0] < xs[1] && xs[1] < xs[2]);
        let (s, c) = math::sin_cos_approx(0.0);
        assert!(s.abs() < 1e-4 && (c - 1.0).abs() < 1e-4);
    }

    #[test]
    fn loader_rejects_bad_magic() {
        let bad = [0x42u8, 0x41, 0x44, 0x21];
        let mut engine = Tiny::new();
        assert_eq!(engine.load(&bad), Err(NanoError::BadMagic));
    }

    #[test]
    fn kv_bytes_shrinks_when_quantized() {
        let model = build_gguf();
        let mut engine = Tiny::new();
        engine.load(&model).unwrap();

        let f32_bytes = engine.kv_bytes();
        assert_eq!(f32_bytes, Tiny::kv_bytes()); // host/associated form unchanged
        assert_eq!(engine.kv_bytes_active(), f32_bytes);

        engine.set_kv_quantized(true);
        let q8_bytes = engine.kv_bytes();
        assert_eq!(q8_bytes, engine.kv_bytes_active());
        assert!(q8_bytes < f32_bytes, "Q8_0 KV must be smaller");
        // ~1/4 the footprint (34/128 bytes per value).
        assert!(q8_bytes * 3 < f32_bytes, "expected ~4x KV reduction");

        engine.set_kv_quantized(false);
        assert_eq!(engine.kv_bytes(), f32_bytes);
    }

    #[test]
    fn inference_matches_with_kv_quant_on_off() {
        let model = build_gguf();

        let mut plain = Tiny::new();
        plain.load(&model).unwrap();
        let mut out_plain = [0u32; 3];
        let n_plain = plain.infer(&[0], 3, &mut out_plain).unwrap();

        let mut quant = Tiny::new();
        quant.load(&model).unwrap();
        quant.set_kv_quantized(true);
        let mut out_quant = [0u32; 3];
        let n_quant = quant.infer(&[0], 3, &mut out_quant).unwrap();

        assert_eq!(n_plain, n_quant);
        // Deterministic greedy argmax must agree despite lossy KV storage.
        assert_eq!(out_plain, out_quant);
        for &id in out_plain.iter() {
            assert!((id as usize) < 4);
        }
    }

    #[test]
    fn infer_is_deterministic() {
        let model = build_gguf();
        let mut e1 = Tiny::new();
        assert_eq!(e1.load(&model), Ok(()));
        let mut out1 = [0u32; 2];
        let n1 = e1.infer(&[0], 2, &mut out1).unwrap();
        assert_eq!(n1, 2);

        let mut e2 = Tiny::new();
        assert_eq!(e2.load(&model), Ok(()));
        let mut out2 = [0u32; 2];
        let n2 = e2.infer(&[0], 2, &mut out2).unwrap();
        assert_eq!(n2, 2);
        assert_eq!(out1, out2);
        for &id in out1.iter() {
            assert!((id as usize) < 4);
        }
    }

    #[test]
    fn infer_respects_output_bounds() {
        let model = build_gguf();
        let mut engine = Tiny::new();
        engine.load(&model).unwrap();
        let mut out = [0u32; 1];
        let n = engine.infer(&[0], 8, &mut out).unwrap();
        assert!(n <= 1);
    }
}
