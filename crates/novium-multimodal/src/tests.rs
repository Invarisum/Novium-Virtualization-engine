//! Unit tests for the multimodal primitives.

use crate::audio::{audio_embed, mel_to_frames, AudioConfig};
use crate::fusion::{fuse_with_text, interleave, modality_mask, Modality, ModalityChunk};
use crate::vision::{image_to_patches, patch_embed, tile_positional, VisionConfig};

// ---------------------------------------------------------------------------
// vision
// ---------------------------------------------------------------------------

#[test]
fn vision_config_validate_and_patch_count() {
    let cfg = VisionConfig::new(8, 4, 3, 16);
    assert_eq!(cfg.num_patches, 4);
    assert_eq!(cfg.patch_count(), 4);
    assert_eq!(cfg.patch_dim(), 4 * 4 * 3);
    assert!(cfg.validate().is_ok());

    let non_divisible = VisionConfig::new(8, 3, 3, 16);
    assert!(non_divisible.validate().is_err());

    let mut inconsistent = VisionConfig::new(8, 4, 3, 16);
    inconsistent.num_patches = 5;
    assert!(inconsistent.validate().is_err());

    assert!(VisionConfig::new(0, 4, 3, 16).validate().is_err());
    assert!(VisionConfig::new(8, 0, 3, 16).validate().is_err());
}

#[test]
fn image_to_patches_splits_row_major_hwc() {
    // 4x4 grayscale -> four 2x2 patches (patch_dim = 4).
    let cfg = VisionConfig::new(4, 2, 1, 3);
    let rgb: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let patches = image_to_patches(&rgb, &cfg).unwrap();

    assert_eq!(patches.len(), 4);
    assert!(patches.iter().all(|p| p.len() == 4));
    assert_eq!(patches[0], vec![0., 1., 4., 5.]);
    assert_eq!(patches[1], vec![2., 3., 6., 7.]);
    assert_eq!(patches[2], vec![8., 9., 12., 13.]);
    assert_eq!(patches[3], vec![10., 11., 14., 15.]);
}

#[test]
fn image_to_patches_handles_interleaved_channels() {
    // 2x2 RGB: pixels (0,0)=(1,2,3), (1,0)=(4,5,6), (0,1)=(7,8,9), (1,1)=(10,11,12).
    let cfg = VisionConfig::new(2, 2, 3, 4);
    let rgb = vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
    let patches = image_to_patches(&rgb, &cfg).unwrap();
    assert_eq!(patches.len(), 1);
    assert_eq!(patches[0], rgb);
}

#[test]
fn image_to_patches_rejects_invalid_inputs() {
    let cfg = VisionConfig::new(4, 2, 1, 3);
    assert!(image_to_patches(&vec![0.0; 15], &cfg).is_err());
    assert!(image_to_patches(&vec![0.0; 17], &cfg).is_err());

    let bad_geometry = VisionConfig::new(4, 3, 1, 3);
    assert!(image_to_patches(&vec![0.0; 16], &bad_geometry).is_err());
}

#[test]
fn patch_embed_projection_shape_and_values() {
    let cfg = VisionConfig::new(4, 2, 1, 3); // patch_dim 4 -> hidden 3
    let rgb: Vec<f32> = (0..16).map(|v| v as f32).collect();
    let patches = image_to_patches(&rgb, &cfg).unwrap();

    // GGUF row-major: three rows of four; keep the first three inputs.
    let proj = vec![
        1., 0., 0., 0., //
        0., 1., 0., 0., //
        0., 0., 1., 0., //
    ];
    let emb = patch_embed(&patches, &proj, &cfg);
    assert_eq!(emb.len(), 4);
    assert!(emb.iter().all(|e| e.len() == 3));
    assert_eq!(emb[0], vec![0., 1., 4.]);
    assert_eq!(emb[3], vec![10., 11., 14.]);

    // Wrong projection length and malformed patch are both rejected.
    assert!(patch_embed(&patches, &proj[..11], &cfg).is_empty());
    assert!(patch_embed(&[vec![0.0; 3]], &proj, &cfg).is_empty());
    assert!(patch_embed(&[], &proj, &cfg).is_empty());
}

#[test]
fn tile_positional_adds_bias_in_place() {
    let mut embeds = vec![vec![1., 2., 3.], vec![4., 5., 6.]];
    let pos = vec![0.5, 0.5, 0.5, 1., 1., 1.];
    tile_positional(&mut embeds, &pos);
    assert_eq!(embeds[0], vec![1.5, 2.5, 3.5]);
    assert_eq!(embeds[1], vec![5., 6., 7.]);

    // A short table simply leaves the remaining dimensions unchanged.
    let mut short = vec![vec![1., 2.]];
    tile_positional(&mut short, &[10.]);
    assert_eq!(short[0], vec![11., 2.]);
}

// ---------------------------------------------------------------------------
// audio
// ---------------------------------------------------------------------------

#[test]
fn mel_to_frames_splits_rows() {
    let cfg = AudioConfig::new(16_000, 4, 3, 5);
    let mel: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let frames = mel_to_frames(&mel, &cfg).unwrap();
    assert_eq!(frames.len(), 3);
    assert!(frames.iter().all(|f| f.len() == 4));
    assert_eq!(frames[0], vec![0., 1., 2., 3.]);
    assert_eq!(frames[1], vec![4., 5., 6., 7.]);
    assert_eq!(frames[2], vec![8., 9., 10., 11.]);
}

#[test]
fn mel_to_frames_rejects_invalid_inputs() {
    let cfg = AudioConfig::new(16_000, 4, 3, 5);
    assert!(mel_to_frames(&vec![0.0; 11], &cfg).is_err());
    assert!(mel_to_frames(&vec![0.0; 13], &cfg).is_err());
    assert!(AudioConfig::new(0, 4, 3, 5).validate().is_err());
    assert!(AudioConfig::new(16_000, 0, 3, 5).validate().is_err());
    assert!(mel_to_frames(&[], &AudioConfig::new(16_000, 4, 0, 5)).is_err());
}

#[test]
fn audio_embed_projection_shape_and_values() {
    let cfg = AudioConfig::new(16_000, 4, 2, 3);
    let frames = vec![vec![1., 2., 3., 4.], vec![5., 6., 7., 8.]];
    let proj = vec![
        1., 0., 0., 0., //
        0., 1., 0., 0., //
        0., 0., 1., 0., //
    ];
    let emb = audio_embed(&frames, &proj, &cfg);
    assert_eq!(emb.len(), 2);
    assert!(emb.iter().all(|e| e.len() == 3));
    assert_eq!(emb[0], vec![1., 2., 3.]);
    assert_eq!(emb[1], vec![5., 6., 7.]);

    assert!(audio_embed(&frames, &proj[..11], &cfg).is_empty());
    assert!(audio_embed(&[vec![0.0; 3]], &proj, &cfg).is_empty());
    assert!(audio_embed(&[], &proj, &cfg).is_empty());
}

// ---------------------------------------------------------------------------
// fusion
// ---------------------------------------------------------------------------

#[test]
fn interleave_emits_markers_before_multimodal_chunks() {
    let chunks = vec![
        ModalityChunk {
            modality: Modality::Text,
            embeddings: vec![vec![1., 1., 1.], vec![2., 2., 2.]],
        },
        ModalityChunk {
            modality: Modality::Image,
            embeddings: vec![vec![3., 3., 3.], vec![4., 4., 4.]],
        },
        ModalityChunk {
            modality: Modality::Audio,
            embeddings: vec![vec![5., 5., 5.]],
        },
    ];
    let out = interleave(&chunks);
    assert_eq!(out.len(), 7);
    assert_eq!(out[0], vec![1., 1., 1.]);
    assert_eq!(out[1], vec![2., 2., 2.]);
    assert_eq!(out[2], vec![0., 0., 0.]); // <image> marker
    assert_eq!(out[3], vec![3., 3., 3.]);
    assert_eq!(out[4], vec![4., 4., 4.]);
    assert_eq!(out[5], vec![0., 0., 0.]); // <audio> marker
    assert_eq!(out[6], vec![5., 5., 5.]);
}

#[test]
fn interleave_is_deterministic_and_skips_malformed() {
    let chunks = vec![
        ModalityChunk {
            modality: Modality::Image,
            embeddings: vec![vec![7.; 2], vec![8.; 3], vec![9.; 2]],
        },
        ModalityChunk {
            modality: Modality::Text,
            embeddings: vec![vec![6.; 2]],
        },
    ];
    let out = interleave(&chunks);
    // dim inferred as 2; the length-3 embedding is skipped.
    assert_eq!(
        out,
        vec![vec![0., 0.], vec![7., 7.], vec![9., 9.], vec![6., 6.]]
    );
    assert_eq!(out, interleave(&chunks));

    assert!(interleave(&[]).is_empty());
    assert!(interleave(&[ModalityChunk {
        modality: Modality::Text,
        embeddings: vec![],
    }])
    .is_empty());
}

#[test]
fn fuse_with_text_inserts_stream_at_position() {
    let text: Vec<Vec<f32>> = (0..4).map(|i| vec![i as f32; 3]).collect();
    let chunks = vec![ModalityChunk {
        modality: Modality::Image,
        embeddings: vec![vec![9.; 3]],
    }];

    let out = fuse_with_text(&text, &chunks, 2);
    assert_eq!(out.len(), 6);
    assert_eq!(out[0], vec![0.; 3]);
    assert_eq!(out[1], vec![1.; 3]);
    assert_eq!(out[2], vec![0.; 3]); // <image> marker
    assert_eq!(out[3], vec![9.; 3]); // image embedding
    assert_eq!(out[4], vec![2.; 3]);
    assert_eq!(out[5], vec![3.; 3]);

    // Out-of-range insertion is clamped to the end of the text stream.
    let clamped = fuse_with_text(&text, &chunks, usize::MAX);
    assert_eq!(clamped.len(), 6);
    assert_eq!(clamped[0], vec![0.; 3]);
    assert_eq!(clamped[3], vec![3.; 3]);
    assert_eq!(clamped[4], vec![0.; 3]);
    assert_eq!(clamped[5], vec![9.; 3]);

    // No chunks -> text is returned unchanged.
    assert_eq!(fuse_with_text(&text, &[], 1), text);
}

#[test]
fn modality_mask_marks_non_text_positions() {
    let mask = modality_mask(&[
        Modality::Text,
        Modality::Image,
        Modality::Audio,
        Modality::Text,
    ]);
    assert_eq!(mask, vec![false, true, true, false]);
    assert!(modality_mask(&[]).is_empty());
}
