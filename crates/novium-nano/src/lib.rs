//! # novium-nano
//!
//! A `#![no_std]`, zero-allocation, fixed-capacity GGUF inference engine for
//! microcontrollers and WebAssembly. It is the bare-metal inference backend
//! for the Novium Virtualization Engine.
//!
//! All buffers (KV cache, scratch, dequantization workspace) are inline in
//! the engine struct. The geometry is fixed by const generics and validated
//! against the fixed `NANO_MAX_*` capacities at load time, so no allocator is
//! ever required.
//!
//! ## Safety / lifetime contract
//!
//! [`NanoEngine::load`] borrows the raw GGUF byte slice and stores raw
//! pointers into it. **The caller must keep that byte slice alive and
//! immutable for as long as the engine is used after loading.**

#![cfg_attr(not(test), no_std)]

// Host builds have no bare-metal panic handler, so link `std` there to
// supply it (the `#![no_std]` attribute still keeps the core prelude).
// WASM and bare-metal MCU targets (`target_os = "none"`) stay genuinely
// no_std and must provide their own panic handler in the final image.
#[cfg(not(any(target_arch = "wasm32", target_os = "none")))]
extern crate std;

pub mod math;
pub mod quant;

mod engine;
mod loader;

#[cfg(feature = "wasm")]
mod wasm;

pub use engine::NanoEngine;
pub use engine::{NANO_MAX_DESCS, NANO_MAX_KV, NANO_MAX_SCRATCH, NANO_MAX_WEIGHTS};

/// Errors returned by the nano engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanoError {
    BadMagic,
    UnsupportedVersion,
    UnsupportedTensorType,
    MissingTensor,
    BufferTooSmall,
    ShapeMismatch,
    ContextTooLarge,
    InvalidToken,
    ModelNotLoaded,
}

impl NanoError {
    /// Short human-readable description of the error.
    pub fn as_str(&self) -> &'static str {
        match self {
            NanoError::BadMagic => "bad GGUF magic",
            NanoError::UnsupportedVersion => "unsupported GGUF version",
            NanoError::UnsupportedTensorType => "unsupported tensor type",
            NanoError::MissingTensor => "required tensor missing",
            NanoError::BufferTooSmall => "buffer too small",
            NanoError::ShapeMismatch => "shape mismatch",
            NanoError::ContextTooLarge => "context length exceeded",
            NanoError::InvalidToken => "invalid token id",
            NanoError::ModelNotLoaded => "model not loaded",
        }
    }
}

/// Convenience result alias used throughout the crate.
pub type NanoResult<T> = Result<T, NanoError>;
