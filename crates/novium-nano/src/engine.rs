//! The fixed-shape inference engine.
//!
//! All backing storage uses fixed inline capacities (see the `NANO_MAX_*`
//! constants) rather than const-generic array lengths. Stable Rust does not
//! permit const-generic parameters in const operations such as array
//! lengths, so the geometry generics are used only for **runtime** shape
//! validation and indexing. [`NanoEngine::load`] rejects any geometry that
//! does not fit these capacities.

use crate::{math, quant, NanoError, NanoResult};

/// Maximum number of resolved tensor descriptors (`1 + 9 * LAYERS + 2`).
pub const NANO_MAX_DESCS: usize = 64;

/// Maximum number of f32 elements in each of the K and V caches
/// (`HEADS * CTX * KV_DIM`). 8_192 elements = 32 KiB per cache. The WASM
/// default geometry needs 1 * 64 * 64 = 4_096, so this leaves 2x headroom.
pub const NANO_MAX_KV: usize = 1 << 13;

/// Maximum number of f32 elements in the reusable dequantization workspace
/// (the largest weight tensor). 65_536 elements = 256 KiB. The WASM default
/// needs `VOCAB * DIM = 16_384`, leaving 4x headroom.
pub const NANO_MAX_WEIGHTS: usize = 1 << 16;

/// Maximum number of f32 elements in each per-token scratch vector
/// (`DIM`, `HIDDEN`, `HEADS * KV_DIM`, `CTX` or `VOCAB`). 2_048 elements =
/// 8 KiB per vector; the WASM default needs at most 256.
pub const NANO_MAX_SCRATCH: usize = 1 << 11;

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
pub(crate) fn read_f32_into(
    descs: &[TensorDesc],
    name: &[u8],
    dst: &mut [f32],
) -> NanoResult<()> {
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

/// out[o] = sum_i w[o * n_in + i] * x[i], with `n_in = x.len()`.
fn matmul(out: &mut [f32], w: &[f32], x: &[f32]) {
    let n_in = x.len();
    for (o, d) in out.iter_mut().enumerate() {
        let row = &w[o * n_in..(o + 1) * n_in];
        *d = math::dot_f32(row, x);
    }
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
    pub(crate) k_cache: [f32; NANO_MAX_KV],
    pub(crate) v_cache: [f32; NANO_MAX_KV],
    pub(crate) kv_len: usize,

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

    // Reusable dequantization workspace for weights.
    pub(crate) wbuf: [f32; NANO_MAX_WEIGHTS],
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
            k_cache: [0.0; NANO_MAX_KV],
            v_cache: [0.0; NANO_MAX_KV],
            kv_len: 0,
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
        }
    }

    /// Size in bytes of the fixed K + V cache allocation.
    pub const fn kv_bytes() -> usize {
        2 * NANO_MAX_KV * core::mem::size_of::<f32>()
    }

    /// Size in bytes of the fixed dequantized-weight workspace.
    pub const fn weights_bytes() -> usize {
        NANO_MAX_WEIGHTS * core::mem::size_of::<f32>()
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
        let kv_elems = attn_out
            .checked_mul(CTX)
            .ok_or(NanoError::ShapeMismatch)?;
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

    /// Clear the KV cache and reset the position counter.
    pub fn reset(&mut self) {
        for v in self.k_cache.iter_mut() {
            *v = 0.0;
        }
        for v in self.v_cache.iter_mut() {
            *v = 0.0;
        }
        self.kv_len = 0;
    }

    /// Load a GGUF byte buffer into the engine. See the module-level docs
    /// for the required backing-buffer lifetime.
    pub fn load(&mut self, gguf_bytes: &[u8]) -> NanoResult<()> {
        Self::validate_geometry()?;
        self.load_into(gguf_bytes)
    }

    /// Copy the embedding row for `token` into `self.x`.
    fn embed(&mut self, token: u32) -> NanoResult<()> {
        let idx = token as usize;
        if idx >= VOCAB {
            return Err(NanoError::InvalidToken);
        }
        let n = VOCAB * DIM;
        read_f32_into(&self.descs, b"token_embd.weight", &mut self.wbuf[..n])?;
        let base = idx * DIM;
        self.x[..DIM].copy_from_slice(&self.wbuf[base..base + DIM]);
        Ok(())
    }

    /// Run one transformer block (index `layer`) on `self.x`.
    fn layer_forward(&mut self, layer: usize) -> NanoResult<()> {
        let attn_out = HEADS * KV_DIM;
        let pos = self.kv_len;
        let mut name = [0u8; 40];

        // --- Attention pre-norm ---
        let n = blk_name(layer, b"attn_norm", &mut name);
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..DIM])?;
        rmsnorm(
            &mut self.xb[..DIM],
            &self.x[..DIM],
            &self.wbuf[..DIM],
        );

        // --- Q / K / V projections ---
        let n = blk_name(layer, b"attn_q", &mut name);
        let nq = attn_out * DIM;
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..nq])?;
        matmul(&mut self.q[..attn_out], &self.wbuf[..nq], &self.xb[..DIM]);

        let n = blk_name(layer, b"attn_k", &mut name);
        let nkv = attn_out * DIM;
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..nkv])?;
        matmul(&mut self.k[..attn_out], &self.wbuf[..nkv], &self.xb[..DIM]);

        rope::<KV_DIM>(&mut self.q[..attn_out], pos);
        rope::<KV_DIM>(&mut self.k[..attn_out], pos);

        let n = blk_name(layer, b"attn_v", &mut name);
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..nkv])?;
        matmul(&mut self.v[..attn_out], &self.wbuf[..nkv], &self.xb[..DIM]);

        // Store K and V at this position in the shared cache.
        let row = pos * KV_DIM;
        let mut h = 0;
        while h < HEADS {
            let base = h * CTX * KV_DIM + row;
            let mut d = 0;
            while d < KV_DIM {
                self.k_cache[base + d] = self.k[h * KV_DIM + d];
                self.v_cache[base + d] = self.v[h * KV_DIM + d];
                d += 1;
            }
            h += 1;
        }

        // --- Causal attention over every cached position (0..=pos) ---
        let scale = math::rsqrt(KV_DIM as f32);
        let mut head = 0;
        while head < HEADS {
            let qbase = head * KV_DIM;
            let mut t = 0;
            while t <= pos {
                let kbase = head * CTX * KV_DIM + t * KV_DIM;
                let mut s = 0.0_f32;
                let mut d = 0;
                while d < KV_DIM {
                    s += self.q[qbase + d] * self.k_cache[kbase + d];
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
                let vbase = head * CTX * KV_DIM + t * KV_DIM;
                let a = self.att[t];
                let mut d = 0;
                while d < KV_DIM {
                    self.xb[qbase + d] += a * self.v_cache[vbase + d];
                    d += 1;
                }
                t += 1;
            }
            head += 1;
        }

        // --- Attention output projection + residual ---
        let n = blk_name(layer, b"attn_output", &mut name);
        let no = DIM * attn_out;
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..no])?;
        matmul(
            &mut self.xb2[..DIM],
            &self.wbuf[..no],
            &self.xb[..attn_out],
        );
        let mut i = 0;
        while i < DIM {
            self.x[i] += self.xb2[i];
            i += 1;
        }

        // --- FFN pre-norm ---
        let n = blk_name(layer, b"ffn_norm", &mut name);
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..DIM])?;
        rmsnorm(
            &mut self.xb[..DIM],
            &self.x[..DIM],
            &self.wbuf[..DIM],
        );

        // --- SwiGLU FFN ---
        let n = blk_name(layer, b"ffn_gate", &mut name);
        let ng = HIDDEN * DIM;
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..ng])?;
        matmul(&mut self.hb[..HIDDEN], &self.wbuf[..ng], &self.xb[..DIM]);

        let n = blk_name(layer, b"ffn_up", &mut name);
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..ng])?;
        matmul(&mut self.hb2[..HIDDEN], &self.wbuf[..ng], &self.xb[..DIM]);

        let mut i = 0;
        while i < HIDDEN {
            let a = self.hb[i];
            let silu = a / (1.0 + math::exp_approx(-a));
            self.hb[i] = silu * self.hb2[i];
            i += 1;
        }

        let n = blk_name(layer, b"ffn_down", &mut name);
        let nd = DIM * HIDDEN;
        read_f32_into(&self.descs, &name[..n], &mut self.wbuf[..nd])?;
        matmul(&mut self.xb2[..DIM], &self.wbuf[..nd], &self.hb[..HIDDEN]);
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
        rmsnorm(
            &mut self.xb[..DIM],
            &self.x[..DIM],
            &self.wbuf[..DIM],
        );

        let n = VOCAB * DIM;
        read_f32_into(&self.descs, b"output.weight", &mut self.wbuf[..n])?;
        matmul(&mut self.logits[..VOCAB], &self.wbuf[..n], &self.xb[..DIM]);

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
