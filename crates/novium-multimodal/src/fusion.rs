//! Fuse vision/audio embeddings into the text token stream.
//!
//! The generic transformer consumes a flat sequence of equally sized vectors.
//! This module lays out text, image and audio embeddings in a deterministic
//! order and inserts zero-valued placeholder vectors that stand in for the
//! `<image>` / `<audio>` markers so the text model can attend to modality
//! boundaries.

use serde::{Deserialize, Serialize};

/// Which encoder produced a block of embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Modality {
    Text,
    Image,
    Audio,
}

/// A contiguous run of embeddings from one modality.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModalityChunk {
    pub modality: Modality,
    pub embeddings: Vec<Vec<f32>>,
}

/// Lay out modality chunks into a single token stream.
///
/// Chunks are emitted in the order given (deterministic). A zero vector of
/// `hidden_dim` is inserted **before** every [`Modality::Image`] or
/// [`Modality::Audio`] chunk, representing the `<image>` / `<audio>` marker.
/// [`Modality::Text`] chunks contribute their embeddings directly with no
/// marker.
///
/// `hidden_dim` is inferred from the first non-empty embedding found across
/// all chunks. Embeddings whose length differs from it are skipped so the
/// returned stream has a uniform vector width. If no usable embedding exists,
/// an empty vector is returned.
pub fn interleave(chunks: &[ModalityChunk]) -> Vec<Vec<f32>> {
    let dim = chunks
        .iter()
        .flat_map(|chunk| chunk.embeddings.iter())
        .find(|emb| !emb.is_empty())
        .map_or(0, |emb| emb.len());
    if dim == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for chunk in chunks {
        if matches!(chunk.modality, Modality::Image | Modality::Audio) {
            out.push(vec![0.0f32; dim]);
        }
        for emb in &chunk.embeddings {
            if emb.len() == dim {
                out.push(emb.clone());
            }
        }
    }
    out
}

/// Insert the interleaved multimodal stream into a text token stream.
///
/// `insert_at` is clamped to `text.len()`. The result is
/// `text[..at] ++ interleave(chunks) ++ text[at..]`.
pub fn fuse_with_text(
    text: &[Vec<f32>],
    chunks: &[ModalityChunk],
    insert_at: usize,
) -> Vec<Vec<f32>> {
    let at = insert_at.min(text.len());
    let multimodal = interleave(chunks);

    let mut out = Vec::with_capacity(text.len().saturating_add(multimodal.len()));
    out.extend_from_slice(&text[..at]);
    out.extend(multimodal);
    out.extend_from_slice(&text[at..]);
    out
}

/// Boolean mask over a modality sequence.
///
/// Returns `true` for multimodal positions ([`Modality::Image`] /
/// [`Modality::Audio`]) and `false` for plain [`Modality::Text`] positions.
/// This identifies the token positions a text-only attention path may want to
/// mask out or treat specially.
pub fn modality_mask(tokens: &[Modality]) -> Vec<bool> {
    tokens.iter().map(|&m| m != Modality::Text).collect()
}
