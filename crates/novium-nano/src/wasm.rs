//! Flat-memory WebAssembly FFI. Enabled with the `wasm` feature.
//!
//! ## Fixed geometry
//!
//! The single global engine uses:
//!
//! - `DIM = 64`, `HIDDEN = 128`, `LAYERS = 1`
//! - `HEADS = 1`, `KV_DIM = 64`, `VOCAB = 256`, `CTX = 64`
//!
//! **The GGUF model passed to `nano_init` must match this geometry exactly**
//! (embedding/output width 64, FFN width 128, one block, one head of dim
//! 64, 256-token vocabulary, context 64).
//!
//! ## Safety
//!
//! The engine lives in a `static mut`. All access goes through a raw pointer
//! obtained with `addr_of_mut!` (never through a `&mut` to the static itself);
//! callers must never invoke these exports re-entrantly or from multiple
//! threads. The model byte buffer passed to `nano_init` must remain mapped
//! and immutable in linear memory for as long as the module is used, because
//! the engine stores raw pointers into it. `nano_infer`'s pointers must
//! reference valid, non-overlapping linear-memory regions of the given
//! lengths.

use crate::NanoEngine;

/// Geometry: see module docs.
pub type Nano = NanoEngine<64, 128, 1, 1, 64, 256, 64>;

struct EngineCell(Nano);

// SAFETY: WebAssembly flat memory is single-threaded for this backend and
// every access to ENGINE goes through a raw pointer inside an unsafe block
// with no other borrow outstanding (documented above).
unsafe impl Sync for EngineCell {}

static mut ENGINE: EngineCell = EngineCell(Nano::new());

/// Raw pointer to the engine; creating it does not form a reference to the
/// `static mut`, avoiding `static_mut_refs` warnings / UB hazards.
unsafe fn engine_mut() -> *mut Nano {
    core::ptr::addr_of_mut!(ENGINE.0)
}

/// Map a [`crate::NanoError`] to a stable negative FFI error code.
fn err_code(e: crate::NanoError) -> i32 {
    -(e as i32) - 1
}

/// Load a GGUF model from WASM linear memory.
///
/// Returns `0` on success or a negative error code on failure. The bytes at
/// `model_ptr` must stay valid and immutable afterwards.
#[no_mangle]
pub unsafe extern "C" fn nano_init(model_ptr: *const u8, model_len: usize) -> i32 {
    if model_ptr.is_null() {
        return err_code(crate::NanoError::BufferTooSmall);
    }
    let bytes = core::slice::from_raw_parts(model_ptr, model_len);
    match (*engine_mut()).load(bytes) {
        Ok(()) => 0,
        Err(e) => err_code(e),
    }
}

/// Run greedy inference from WASM linear memory.
///
/// `prompt_ptr`/`out_ptr` must reference valid buffers of `prompt_len` and
/// `max_tokens` elements. Returns the number of generated ids (>= 0) or a
/// negative error code.
#[no_mangle]
pub unsafe extern "C" fn nano_infer(
    prompt_ptr: *const u32,
    prompt_len: usize,
    out_ptr: *mut u32,
    max_tokens: usize,
) -> i32 {
    if prompt_ptr.is_null() || out_ptr.is_null() {
        return err_code(crate::NanoError::BufferTooSmall);
    }
    let prompt = core::slice::from_raw_parts(prompt_ptr, prompt_len);
    let out = core::slice::from_raw_parts_mut(out_ptr, max_tokens);
    match (*engine_mut()).infer(prompt, max_tokens, out) {
        Ok(n) => n as i32,
        Err(e) => err_code(e),
    }
}

/// Clear the KV cache of the global engine.
#[no_mangle]
pub unsafe extern "C" fn nano_reset() {
    (*engine_mut()).reset();
}

/// Return the KV-cache size in bytes for the fixed geometry.
#[no_mangle]
pub unsafe extern "C" fn nano_kv_bytes() -> usize {
    Nano::kv_bytes()
}
