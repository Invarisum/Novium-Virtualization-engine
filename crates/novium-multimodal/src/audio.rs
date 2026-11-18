//! Audio-side encoding primitives.
//!
//! Works on pre-computed mel spectrograms (flat f32 tensors), not on encoded
//! audio files. The projection matrix follows the GGUF row-major convention
//! used throughout the workspace.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// Geometry of an audio mel-spectrogram encoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioConfig {
    /// Sampling rate of the original waveform (Hz). Informational / for
    /// upstream resampling; no codec work is done here.
    pub sample_rate: u32,
    /// Number of mel frequency bins per frame.
    pub mel_bins: usize,
    /// Number of time frames in the spectrogram.
    pub frames: usize,
    /// Transformer hidden dimension each frame is projected to.
    pub hidden_dim: usize,
}

impl AudioConfig {
    /// Construct an audio config from its four numeric parameters.
    pub fn new(sample_rate: u32, mel_bins: usize, frames: usize, hidden_dim: usize) -> Self {
        Self {
            sample_rate,
            mel_bins,
            frames,
            hidden_dim,
        }
    }

    /// Check that all dimensions are non-zero.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.sample_rate > 0, "sample_rate must be > 0");
        ensure!(self.mel_bins > 0, "mel_bins must be > 0");
        ensure!(self.frames > 0, "frames must be > 0");
        ensure!(self.hidden_dim > 0, "hidden_dim must be > 0");
        Ok(())
    }
}

/// Split a flat mel spectrogram into per-time-frame vectors.
///
/// # Layout
///
/// `mel` is a row-major `frames × mel_bins` tensor with **time as the outer
/// axis**: frame `t`, mel bin `b` is at `mel[t * mel_bins + b]`. Exactly
/// `frames * mel_bins` floats are required. The result has `frames` rows of
/// `mel_bins` values each. A `mel_bins × frames` (frequency-major) buffer must
/// be transposed by the caller first.
pub fn mel_to_frames(mel: &[f32], cfg: &AudioConfig) -> Result<Vec<Vec<f32>>> {
    cfg.validate()?;
    let expected = cfg
        .frames
        .checked_mul(cfg.mel_bins)
        .ok_or_else(|| anyhow::anyhow!("audio dimensions overflow usize"))?;
    ensure!(
        mel.len() == expected,
        "mel buffer length {} does not match frames * mel_bins ({})",
        mel.len(),
        expected
    );

    Ok(mel.chunks(cfg.mel_bins).map(|row| row.to_vec()).collect())
}

/// Project each mel frame to `hidden_dim` with a linear (GGUF row-major) matrix.
///
/// `proj` has shape `[hidden_dim, mel_bins]`, stored row-major: output channel
/// `o`'s weight row begins at `o * mel_bins`, matching
/// [`novium_virt_kernels::matmul_f32`]. One embedding is returned per frame;
/// an empty vector is returned on any shape mismatch.
pub fn audio_embed(frames: &[Vec<f32>], proj: &[f32], cfg: &AudioConfig) -> Vec<Vec<f32>> {
    let bins = cfg.mel_bins;
    let hidden = cfg.hidden_dim;
    if frames.is_empty() || bins == 0 || hidden == 0 {
        return Vec::new();
    }
    if proj.len() != hidden.saturating_mul(bins) {
        return Vec::new();
    }

    let mut flat = Vec::with_capacity(frames.len().saturating_mul(bins));
    for frame in frames {
        if frame.len() != bins {
            return Vec::new();
        }
        flat.extend_from_slice(frame);
    }

    let mut out = vec![0.0f32; frames.len().saturating_mul(hidden)];
    novium_virt_kernels::matmul_f32(&flat, proj, &mut out, frames.len(), hidden, bins);
    out.chunks(hidden).map(|row| row.to_vec()).collect()
}
