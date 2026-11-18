//! Minimal GGUF v2/v3 parser. Reads the header, metadata and tensor infos
//! directly from a byte slice, resolving only the descriptors the engine
//! needs. No allocation and no `std`.

use crate::engine::{
    expected_elements, slot_for_name, NanoEngine, TensorDesc, NANO_MAX_DESCS,
};
use crate::{NanoError, NanoResult};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Read `n` bytes at the cursor, advancing it; bounds-checked.
fn take<'a>(bytes: &'a [u8], cur: &mut usize, n: usize) -> NanoResult<&'a [u8]> {
    let end = cur.checked_add(n).ok_or(NanoError::BufferTooSmall)?;
    if end > bytes.len() {
        return Err(NanoError::BufferTooSmall);
    }
    let s = &bytes[*cur..end];
    *cur = end;
    Ok(s)
}

fn read_u32(bytes: &[u8], cur: &mut usize) -> NanoResult<u32> {
    let s = take(bytes, cur, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], cur: &mut usize) -> NanoResult<u64> {
    let s = take(bytes, cur, 8)?;
    Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
}

/// GGUF string: u64 length followed by that many bytes.
fn read_str<'a>(bytes: &'a [u8], cur: &mut usize) -> NanoResult<&'a [u8]> {
    let n = read_u64(bytes, cur)? as usize;
    take(bytes, cur, n)
}

/// Byte size of a scalar GGUF metadata value type.
fn metadata_scalar_size(typ: u32) -> NanoResult<usize> {
    match typ {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4 | 5 | 6 => Ok(4),
        10 | 11 | 12 => Ok(8),
        _ => Err(NanoError::ShapeMismatch),
    }
}

/// Consume (skip) one metadata value of the given type.
fn skip_value(bytes: &[u8], cur: &mut usize, typ: u32) -> NanoResult<()> {
    match typ {
        8 => {
            // STRING
            let _ = read_str(bytes, cur)?;
            Ok(())
        }
        9 => {
            // ARRAY: element type (u32), count (u64), then elements.
            let et = read_u32(bytes, cur)?;
            let n = read_u64(bytes, cur)? as usize;
            if et == 8 {
                let mut i = 0;
                while i < n {
                    let _ = read_str(bytes, cur)?;
                    i += 1;
                }
                Ok(())
            } else {
                let sz = metadata_scalar_size(et)?;
                let total = n.checked_mul(sz).ok_or(NanoError::BufferTooSmall)?;
                let _ = take(bytes, cur, total)?;
                Ok(())
            }
        }
        _ => {
            let sz = metadata_scalar_size(typ)?;
            let _ = take(bytes, cur, sz)?;
            Ok(())
        }
    }
}

/// Byte length of a tensor of `elements` elements for a supported quantized type.
fn tensor_byte_len(typ: u32, elements: usize) -> NanoResult<usize> {
    match typ {
        0 => elements.checked_mul(4).ok_or(NanoError::BufferTooSmall),
        1 | 30 => elements.checked_mul(2).ok_or(NanoError::BufferTooSmall),
        2 => elements
            .checked_div(32)
            .and_then(|n| n.checked_mul(18))
            .ok_or(NanoError::ShapeMismatch),
        8 => elements
            .checked_div(32)
            .and_then(|n| n.checked_mul(34))
            .ok_or(NanoError::ShapeMismatch),
        _ => Err(NanoError::UnsupportedTensorType),
    }
}

fn align_up(x: usize, alignment: usize) -> NanoResult<usize> {
    let rem = x % alignment;
    if rem == 0 {
        Ok(x)
    } else {
        x.checked_add(alignment - rem)
            .ok_or(NanoError::BufferTooSmall)
    }
}

/// Fill `engine` by parsing `gguf_bytes`. Implemented as an inherent method
/// so it can touch the engine's private fields.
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
    pub(crate) fn load_into(&mut self, gguf_bytes: &[u8]) -> NanoResult<()> {
        // Start from a clean descriptor table so a failed/repeated load does
        // not leave stale pointers behind.
        for d in self.descs.iter_mut() {
            *d = TensorDesc::EMPTY;
        }
        self.desc_count = 0;
        self.eos_id = u32::MAX;
        self.alignment = 32;
        self.loaded = false;
        self.reset();

        let mut cur = 0usize;

        // ---- Header ----
        if take(gguf_bytes, &mut cur, 4)? != GGUF_MAGIC {
            return Err(NanoError::BadMagic);
        }
        let version = read_u32(gguf_bytes, &mut cur)?;
        if version != 2 && version != 3 {
            return Err(NanoError::UnsupportedVersion);
        }
        let n_tensors = read_u64(gguf_bytes, &mut cur)? as usize;
        let n_kv = read_u64(gguf_bytes, &mut cur)? as usize;

        // ---- Metadata ----
        let mut i = 0;
        while i < n_kv {
            let key = read_str(gguf_bytes, &mut cur)?;
            let vt = read_u32(gguf_bytes, &mut cur)?;

            if key == b"general.alignment" && (vt == 4 || vt == 10) {
                let v = if vt == 4 {
                    read_u32(gguf_bytes, &mut cur)? as u64
                } else {
                    read_u64(gguf_bytes, &mut cur)?
                };
                let a = v as usize;
                self.alignment = if a == 0 || a > 4096 { 32 } else { a };
            } else if key == b"tokenizer.ggml.eos_token_id"
                && (vt == 4 || vt == 5 || vt == 10 || vt == 11)
            {
                let v = if vt == 4 || vt == 5 {
                    read_u32(gguf_bytes, &mut cur)? as u64
                } else {
                    read_u64(gguf_bytes, &mut cur)?
                };
                self.eos_id = v as u32;
            } else {
                skip_value(gguf_bytes, &mut cur, vt)?;
            }
            i += 1;
        }

        // ---- Tensor infos ----
        // Runtime count (generic parameters cannot be used in const
        // operations on stable Rust).
        let expected = 9usize
            .checked_mul(LAYERS)
            .and_then(|v| v.checked_add(3))
            .ok_or(NanoError::ShapeMismatch)?;
        if expected > NANO_MAX_DESCS {
            return Err(NanoError::BufferTooSmall);
        }
        i = 0;
        while i < n_tensors {
            let name = read_str(gguf_bytes, &mut cur)?;
            let n_dims = read_u32(gguf_bytes, &mut cur)? as usize;
            if n_dims > 4 {
                return Err(NanoError::ShapeMismatch);
            }
            let mut elements = 1usize;
            let mut d = 0;
            while d < n_dims {
                let dim = read_u32(gguf_bytes, &mut cur)? as usize;
                elements = elements.checked_mul(dim).ok_or(NanoError::ShapeMismatch)?;
                d += 1;
            }
            let typ = read_u32(gguf_bytes, &mut cur)?;
            let offset = read_u64(gguf_bytes, &mut cur)? as usize;

            if typ != 0 && typ != 1 && typ != 2 && typ != 8 && typ != 30 {
                return Err(NanoError::UnsupportedTensorType);
            }
            let byte_len = tensor_byte_len(typ, elements)?;

            if let Some(slot) = slot_for_name::<LAYERS>(name) {
                if slot >= expected || slot >= NANO_MAX_DESCS {
                    return Err(NanoError::ShapeMismatch);
                }
                // The model's dimensions must match the engine geometry.
                let want = expected_elements::<
                    DIM,
                    HIDDEN,
                    LAYERS,
                    HEADS,
                    KV_DIM,
                    VOCAB,
                >(slot)
                .ok_or(NanoError::ShapeMismatch)?;
                if elements != want {
                    return Err(NanoError::ShapeMismatch);
                }
                let nl = if name.len() > 40 { 40 } else { name.len() };
                let mut nm = [0u8; 40];
                nm[..nl].copy_from_slice(&name[..nl]);
                self.descs[slot] = TensorDesc {
                    name: nm,
                    name_len: nl,
                    ptr: core::ptr::null(),
                    offset,
                    byte_len,
                    elements,
                    typ,
                    present: true,
                };
                self.desc_count += 1;
            }
            i += 1;
        }

        // ---- Align the data section and resolve pointers ----
        let data_offset = align_up(cur, self.alignment)?;
        for desc in self.descs.iter_mut() {
            if !desc.present {
                continue;
            }
            let abs = data_offset
                .checked_add(desc.offset)
                .ok_or(NanoError::BufferTooSmall)?;
            let end = abs
                .checked_add(desc.byte_len)
                .ok_or(NanoError::BufferTooSmall)?;
            if end > gguf_bytes.len() {
                return Err(NanoError::BufferTooSmall);
            }
            // SAFETY: `abs` was bounds-checked against `gguf_bytes`; the
            // caller keeps that buffer alive/immutable (crate contract).
            desc.ptr = unsafe { gguf_bytes.as_ptr().add(abs) };
        }

        // All descriptors the engine actually needs must be present. The
        // remaining fixed-capacity slots are intentionally unused.
        for desc in self.descs.iter().take(expected) {
            if !desc.present {
                return Err(NanoError::MissingTensor);
            }
        }

        self.loaded = true;
        Ok(())
    }
}
