//! # Novium Multimodal
//!
//! Multimodal support primitives for the Novium virtualization engine.
//!
//! This crate turns **pre-decoded numeric tensors** into embedding vectors that
//! can be fused into the text token stream consumed by the generic
//! transformer. It deliberately contains no image/audio codecs: decoding a
//! PNG/JPEG/WAV into floats is the caller's job.
//!
//! Pipeline:
//!
//! ```text
//!   RGB f32 buffer --vision::image_to_patches--> patches
//!                  --vision::patch_embed-------> image embeddings
//!                  --vision::tile_positional---> + 2-D bias
//!   mel f32 buffer --audio::mel_to_frames------> mel frames
//!                  --audio::audio_embed--------> audio embeddings
//!   [text | image | audio chunks] --fusion::interleave/fuse_with_text--> token stream
//! ```
//!
//! Projection matrices are expected in GGUF row-major layout (rows = output
//! channels), matching [`novium_virt_kernels::matmul_f32`].

pub mod audio;
pub mod fusion;
pub mod vision;

#[cfg(test)]
mod tests;

pub use audio::{audio_embed, mel_to_frames, AudioConfig};
pub use fusion::{fuse_with_text, interleave, modality_mask, Modality, ModalityChunk};
pub use vision::{image_to_patches, patch_embed, tile_positional, VisionConfig};
