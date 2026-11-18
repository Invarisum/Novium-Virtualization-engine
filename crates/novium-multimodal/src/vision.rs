//! Vision-side encoding primitives.
//!
//! Operates on pre-decoded numeric tensors only — no PNG/JPEG decoding here.
//! The caller supplies a flat RGB buffer and a projection matrix (typically
//! loaded from GGUF), and this module produces patch embeddings suitable for
//! the generic transformer via [`crate::fusion`].

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// Geometry of a square vision encoder.
///
/// `num_patches` is cached (derived from `image_size / patch_size`) so callers
/// can pre-allocate the token buffer. [`VisionConfig::validate`] verifies that
/// it is consistent with the remaining fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionConfig {
    /// Side length of the square input image, in pixels.
    pub image_size: usize,
    /// Side length of one square patch, in pixels.
    pub patch_size: usize,
    /// Number of channels per pixel (3 for RGB).
    pub channels: usize,
    /// Transformer hidden dimension each patch is projected to.
    pub hidden_dim: usize,
    /// Cached `(image_size / patch_size)^2`.
    pub num_patches: usize,
}

impl VisionConfig {
    /// Build a config, deriving `num_patches` from the grid geometry.
    ///
    /// If `image_size` is not divisible by `patch_size`, `num_patches` is set
    /// to `0` and [`VisionConfig::validate`] will report the error.
    pub fn new(image_size: usize, patch_size: usize, channels: usize, hidden_dim: usize) -> Self {
        let num_patches = if patch_size != 0 && image_size % patch_size == 0 {
            (image_size / patch_size).saturating_pow(2)
        } else {
            0
        };
        Self {
            image_size,
            patch_size,
            channels,
            hidden_dim,
            num_patches,
        }
    }

    /// Check that the geometry is non-degenerate and internally consistent.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.image_size > 0, "image_size must be > 0");
        ensure!(self.patch_size > 0, "patch_size must be > 0");
        ensure!(self.channels > 0, "channels must be > 0");
        ensure!(self.hidden_dim > 0, "hidden_dim must be > 0");
        ensure!(
            self.image_size % self.patch_size == 0,
            "image_size {} is not divisible by patch_size {}",
            self.image_size,
            self.patch_size
        );
        let expected = (self.image_size / self.patch_size).saturating_pow(2);
        ensure!(
            self.num_patches == expected,
            "num_patches {} does not match grid {} (image_size={}, patch_size={})",
            self.num_patches,
            expected,
            self.image_size,
            self.patch_size
        );
        Ok(())
    }

    /// Number of non-overlapping patches in the image grid.
    pub fn patch_count(&self) -> usize {
        self.num_patches
    }

    /// Flattened length of a single patch: `patch_size^2 * channels`.
    pub fn patch_dim(&self) -> usize {
        self.patch_size
            .saturating_mul(self.patch_size)
            .saturating_mul(self.channels)
    }
}

/// Split a flat RGB image into non-overlapping square patches.
///
/// # Layout
///
/// `rgb` is a row-major `image_size × image_size × channels` tensor with the
/// channel axis **interleaved** (HWC / channel-last). The scalar for pixel
/// `(x, y)` and channel `c` lives at:
///
/// ```text
/// index = (y * image_size + x) * channels + c
/// ```
///
/// Exactly `image_size * image_size * channels` floats are required. The
/// returned vector has [`VisionConfig::patch_count`] entries, each of length
/// [`VisionConfig::patch_dim`], ordered row-major over the patch grid
/// (top-left first, then left-to-right, top-to-bottom). A *planar* layout
/// (RRR…GGG…BBB…) is not accepted; de-interleave it before calling.
pub fn image_to_patches(rgb: &[f32], cfg: &VisionConfig) -> Result<Vec<Vec<f32>>> {
    cfg.validate()?;
    let side = cfg.image_size;
    let expected = side
        .checked_mul(side)
        .and_then(|n| n.checked_mul(cfg.channels))
        .ok_or_else(|| anyhow::anyhow!("image dimensions overflow usize"))?;
    ensure!(
        rgb.len() == expected,
        "rgb buffer length {} does not match image_size^2 * channels ({})",
        rgb.len(),
        expected
    );

    let ps = cfg.patch_size;
    let grid = side / ps;
    let channels = cfg.channels;
    let patch_dim = cfg.patch_dim();
    let mut patches = Vec::with_capacity(cfg.num_patches);
    for py in 0..grid {
        for px in 0..grid {
            let mut patch = Vec::with_capacity(patch_dim);
            for iy in 0..ps {
                for ix in 0..ps {
                    let base = ((py * ps + iy) * side + (px * ps + ix)) * channels;
                    patch.extend_from_slice(&rgb[base..base + channels]);
                }
            }
            patches.push(patch);
        }
    }
    Ok(patches)
}

/// Project each patch to `hidden_dim` with a linear (GGUF row-major) matrix.
///
/// `proj` has shape `[hidden_dim, patch_dim]`, stored row-major: output channel
/// `o`'s weight row begins at `o * patch_dim`. This is the layout consumed by
/// [`novium_virt_kernels::matmul_f32`]. One embedding is returned per patch.
/// On any shape mismatch an empty vector is returned (this function is
/// infallible by contract).
pub fn patch_embed(patches: &[Vec<f32>], proj: &[f32], cfg: &VisionConfig) -> Vec<Vec<f32>> {
    let patch_dim = cfg.patch_dim();
    let hidden = cfg.hidden_dim;
    if patches.is_empty() || patch_dim == 0 || hidden == 0 {
        return Vec::new();
    }
    if proj.len() != hidden.saturating_mul(patch_dim) {
        return Vec::new();
    }

    let mut flat = Vec::with_capacity(patches.len().saturating_mul(patch_dim));
    for patch in patches {
        if patch.len() != patch_dim {
            return Vec::new();
        }
        flat.extend_from_slice(patch);
    }

    let mut out = vec![0.0f32; patches.len().saturating_mul(hidden)];
    novium_virt_kernels::matmul_f32(&flat, proj, &mut out, patches.len(), hidden, patch_dim);
    out.chunks(hidden).map(|row| row.to_vec()).collect()
}

/// Add a learned / 2-D positional bias to patch embeddings, in place.
///
/// `pos` is a flat `[num_tiles, hidden_dim]` table stored row-major. Tile `i`
/// receives `pos[i * dim .. i * dim + dim]`, where `dim` is that tile's
/// embedding length. Missing table entries are ignored and extra entries are
/// unused.
pub fn tile_positional(embeds: &mut [Vec<f32>], pos: &[f32]) {
    for (i, emb) in embeds.iter_mut().enumerate() {
        let dim = emb.len();
        if dim == 0 {
            continue;
        }
        let base = i.saturating_mul(dim);
        for (d, value) in emb.iter_mut().enumerate() {
            if let Some(&bias) = pos.get(base + d) {
                *value += bias;
            }
        }
    }
}
