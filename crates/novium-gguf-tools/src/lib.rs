//! Model preparation tooling for GGUF files.
//!
//! Provides three operations used by the engine's model pipeline:
//!
//! * [`inspect`] — parse a GGUF v2/v3 header without loading tensor data.
//! * [`quantize_file`] — stream tensors into a new GGUF v3 file with a
//!   different block format, preserving metadata and alignment.
//! * [`validate`] — check magic, version, alignment and tensor offsets.
//!
//! The crate deliberately depends only on `novium-virt-llm` (for the GGUF
//! parser and dequantizers) and `anyhow`.

mod quantize;

use anyhow::{bail, Context, Result};
use novium_virt_llm::model::gguf::{
    GgufMetadataValue as V, GgufMetadataValueType as T, GgufReader, GgufTensorInfo, GgufTensorType,
};
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Supported output block formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantTarget {
    Q8_0,
    Q4_0,
    Q4K,
    Mxfp4,
}

impl QuantTarget {
    /// Parse a target name (`q8_0`, `q4_0`, `q4k`/`q4_k`, `mxfp4`).
    pub fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }

    fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_0" | "q4" => Ok(Self::Q4_0),
            "q4k" | "q4_k" => Ok(Self::Q4K),
            "mxfp4" | "mxfp_4" => Ok(Self::Mxfp4),
            other => {
                bail!("unknown quantization target '{other}' (expected q8_0, q4_0, q4k or mxfp4)")
            }
        }
    }

    /// Canonical name of the target.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4K => "q4k",
            Self::Mxfp4 => "mxfp4",
        }
    }

    pub(crate) fn tensor_type(self) -> GgufTensorType {
        match self {
            Self::Q8_0 => GgufTensorType::Q8_0,
            Self::Q4_0 => GgufTensorType::Q4_0,
            Self::Q4K => GgufTensorType::Q4K,
            Self::Mxfp4 => GgufTensorType::MXFP4,
        }
    }
}

impl std::str::FromStr for QuantTarget {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl fmt::Display for QuantTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Header/metadata summary produced by [`inspect`].
#[derive(Debug, Clone)]
pub struct ModelSummary {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_keys: Vec<String>,
    pub total_tensor_bytes: u64,
    pub architecture: Option<String>,
    pub vocab_size: Option<usize>,
}

impl fmt::Display for ModelSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "GGUF version:       {}", self.version)?;
        writeln!(f, "Tensor count:       {}", self.tensor_count)?;
        writeln!(f, "Total tensor bytes: {}", self.total_tensor_bytes)?;
        writeln!(
            f,
            "Architecture:       {}",
            self.architecture.as_deref().unwrap_or("(unknown)")
        )?;
        match self.vocab_size {
            Some(v) => writeln!(f, "Vocab size:         {v}")?,
            None => writeln!(f, "Vocab size:         (unknown)")?,
        }
        writeln!(f, "Metadata keys ({}):", self.metadata_keys.len())?;
        for key in &self.metadata_keys {
            writeln!(f, "  {key}")?;
        }
        Ok(())
    }
}

/// Outcome of a [`quantize_file`] call.
#[derive(Debug, Clone, Copy, Default)]
pub struct QuantStats {
    pub tensors: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub skipped: usize,
}

impl fmt::Display for QuantStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "tensors:    {}", self.tensors)?;
        writeln!(f, "skipped:    {}", self.skipped)?;
        writeln!(f, "bytes in:   {}", self.bytes_in)?;
        writeln!(f, "bytes out:  {}", self.bytes_out)
    }
}

/// Outcome of a [`validate`] call.
#[derive(Debug, Clone)]
pub struct ValidationReport {
    pub valid: bool,
    pub errors: Vec<String>,
    pub version: Option<u32>,
    pub tensor_count: u64,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_size: u64,
}

impl fmt::Display for ValidationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "GGUF {}", if self.valid { "OK" } else { "INVALID" })?;
        writeln!(f, "  version:      {:?}", self.version)?;
        writeln!(f, "  tensors:      {}", self.tensor_count)?;
        writeln!(f, "  alignment:    {}", self.alignment)?;
        writeln!(f, "  data offset:  {}", self.data_offset)?;
        writeln!(f, "  file size:    {}", self.file_size)?;
        writeln!(f, "  errors:       {}", self.errors.len())
    }
}

// ---------------------------------------------------------------------------
// Inspection
// ---------------------------------------------------------------------------

/// Parse the GGUF v2/v3 header, metadata and tensor descriptors of `path`.
/// Tensor data is never loaded.
pub fn inspect(path: &Path) -> Result<ModelSummary> {
    let reader =
        GgufReader::open(path).with_context(|| format!("failed to inspect {}", path.display()))?;

    let metadata = reader.metadata();
    let mut metadata_keys: Vec<String> = metadata.keys().cloned().collect();
    metadata_keys.sort();

    let architecture = match metadata.get("general.architecture") {
        Some(V::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    };
    let vocab_size = vocab_size(metadata, architecture.as_deref());
    let total_tensor_bytes = reader.tensors().iter().map(|t| t.byte_size()).sum();

    Ok(ModelSummary {
        version: reader.header().version,
        tensor_count: reader.header().tensor_count,
        metadata_keys,
        total_tensor_bytes,
        architecture,
        vocab_size,
    })
}

fn metadata_number(metadata: &HashMap<String, V>, key: &str) -> Option<u64> {
    match metadata.get(key)? {
        V::Uint8(v) => Some(*v as u64),
        V::Int8(v) => Some(*v as u64),
        V::Uint16(v) => Some(*v as u64),
        V::Int16(v) => Some(*v as u64),
        V::Uint32(v) => Some(*v as u64),
        V::Int32(v) => Some(*v as u64),
        V::Float32(v) => Some(*v as u64),
        V::Uint64(v) => Some(*v),
        V::Int64(v) => Some(*v as u64),
        V::Float64(v) => Some(*v as u64),
        V::Bool(v) => Some(u64::from(*v)),
        V::String(v) => v.parse().ok(),
        V::Array(_) => None,
    }
}

fn vocab_size(metadata: &HashMap<String, V>, architecture: Option<&str>) -> Option<usize> {
    if let Some(V::Array(tokens)) = metadata.get("tokenizer.ggml.tokens") {
        return Some(tokens.len());
    }
    let arch = architecture.unwrap_or("llama");
    for key in [
        format!("{arch}.vocab_size"),
        "tokenizer.ggml.vocab_size".to_string(),
    ] {
        if let Some(value) = metadata_number(metadata, &key) {
            return Some(value as usize);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------------

struct OutTensor {
    name: String,
    dimensions: Vec<u64>,
    tensor_type: GgufTensorType,
    data: Vec<u8>,
}

/// Re-quantize every multi-dimensional tensor of `input` into `target` and
/// write a new, valid GGUF v3 file at `output`.
///
/// One-dimensional tensors (layer norms and other metadata-like tables) keep
/// their original type and bytes. All metadata is preserved and a
/// `general.quantization_version` entry is added.
pub fn quantize_file(input: &Path, output: &Path, target: QuantTarget) -> Result<QuantStats> {
    let mut reader = GgufReader::open(input)
        .with_context(|| format!("failed to open input {}", input.display()))?;

    let alignment = alignment_from_metadata(reader.metadata());
    let mut metadata: Vec<(String, T, V)> = reader
        .metadata()
        .iter()
        .map(|(key, value)| (key.clone(), value_type_of(value), value.clone()))
        .collect();
    metadata.sort_by(|a, b| a.0.cmp(&b.0));

    // Record the format written into this file.
    let version_entry = (
        "general.quantization_version".to_string(),
        T::Uint32,
        V::Uint32(1),
    );
    match metadata
        .iter_mut()
        .find(|entry| entry.0 == "general.quantization_version")
    {
        Some(entry) => *entry = version_entry,
        None => metadata.push(version_entry),
    }
    metadata.sort_by(|a, b| a.0.cmp(&b.0));

    let mut stats = QuantStats::default();
    let mut tensors = Vec::with_capacity(reader.tensors().len());
    for info in reader.tensors().to_vec() {
        let raw = reader.read_tensor_data(&info)?;
        stats.tensors += 1;
        stats.bytes_in += raw.len() as u64;

        // 1-D tensors are metadata-like tables (norms, tokenizer-adjacent
        // vectors) and are kept verbatim, as in mainstream GGUF toolchains.
        if info.dimensions.len() == 1 {
            stats.skipped += 1;
            stats.bytes_out += raw.len() as u64;
            tensors.push(OutTensor {
                name: info.name,
                dimensions: info.dimensions,
                tensor_type: info.tensor_type,
                data: raw,
            });
            continue;
        }

        let (tensor_type, data) =
            quantize::requantize(info.tensor_type, &raw, info.num_elements() as usize, target)
                .with_context(|| format!("failed to quantize tensor '{}'", info.name))?;
        stats.bytes_out += data.len() as u64;
        tensors.push(OutTensor {
            name: info.name,
            dimensions: info.dimensions,
            tensor_type,
            data,
        });
    }

    write_gguf(output, 3, alignment, &metadata, &tensors)
        .with_context(|| format!("failed to write {}", output.display()))?;
    Ok(stats)
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Check a GGUF file's magic, version, alignment and tensor data bounds.
pub fn validate(path: &Path) -> Result<ValidationReport> {
    let mut errors = Vec::new();
    let mut file =
        File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let file_size = file.metadata()?.len();

    let mut magic = [0u8; 4];
    match file.read_exact(&mut magic) {
        Ok(()) if &magic == b"GGUF" => {}
        Ok(()) => errors.push(format!("bad magic: {magic:?} (expected \"GGUF\")")),
        Err(e) => errors.push(format!("cannot read magic: {e}")),
    }

    let mut version = None;
    let mut version_bytes = [0u8; 4];
    if file.read_exact(&mut version_bytes).is_ok() {
        let v = u32::from_le_bytes(version_bytes);
        version = Some(v);
        if v != 2 && v != 3 {
            errors.push(format!("unsupported GGUF version {v} (expected 2 or 3)"));
        }
    } else {
        errors.push("truncated header: missing version".to_string());
    }

    let (alignment, data_offset, tensor_count) = match GgufReader::open(path) {
        Ok(reader) => {
            let alignment = alignment_from_metadata(reader.metadata());
            let data_offset = reader.data_offset();
            let tensor_count = reader.header().tensor_count;

            if data_offset > file_size {
                errors.push(format!(
                    "tensor data offset {data_offset} is past end of file ({file_size})"
                ));
            }
            if data_offset % alignment != 0 {
                errors.push(format!(
                    "tensor data offset {data_offset} is not aligned to {alignment}"
                ));
            }

            for tensor in reader.tensors() {
                let start = data_offset.saturating_add(tensor.offset);
                let end = start.saturating_add(tensor.byte_size());
                if end > file_size {
                    errors.push(format!(
                        "tensor '{}' needs bytes [{start}, {end}) but file is {file_size} bytes",
                        tensor.name
                    ));
                }
                if alignment > 1 && tensor.offset % alignment != 0 {
                    errors.push(format!(
                        "tensor '{}' offset {} is not aligned to {alignment}",
                        tensor.name, tensor.offset
                    ));
                }
            }

            let duplicates = duplicate_tensor_names(reader.tensors());
            for name in duplicates {
                errors.push(format!("duplicate tensor name '{name}'"));
            }

            (alignment, data_offset, tensor_count)
        }
        Err(e) => {
            errors.push(format!("header parse failed: {e:#}"));
            (32, 0, 0)
        }
    };

    Ok(ValidationReport {
        valid: errors.is_empty(),
        errors,
        version,
        tensor_count,
        alignment,
        data_offset,
        file_size,
    })
}

fn duplicate_tensor_names(tensors: &[GgufTensorInfo]) -> Vec<String> {
    let mut seen = HashMap::new();
    let mut duplicates = Vec::new();
    for tensor in tensors {
        if seen.insert(tensor.name.as_str(), ()).is_some() && !duplicates.contains(&tensor.name) {
            duplicates.push(tensor.name.clone());
        }
    }
    duplicates
}

// ---------------------------------------------------------------------------
// GGUF writing helpers
// ---------------------------------------------------------------------------

fn align_up(value: u64, alignment: u64) -> u64 {
    let alignment = alignment.max(1);
    (value + alignment - 1) / alignment * alignment
}

fn alignment_from_metadata(metadata: &HashMap<String, V>) -> u64 {
    match metadata.get("general.alignment") {
        Some(V::Uint32(v)) => *v as u64,
        Some(V::Uint64(v)) => *v,
        Some(V::Int32(v)) if *v > 0 => *v as u64,
        _ => 32,
    }
    // Guard against corrupt metadata declaring an absurd alignment.
    .clamp(1, 1024 * 1024)
}

fn value_type_of(value: &V) -> T {
    match value {
        V::Uint8(_) => T::Uint8,
        V::Int8(_) => T::Int8,
        V::Uint16(_) => T::Uint16,
        V::Int16(_) => T::Int16,
        V::Uint32(_) => T::Uint32,
        V::Int32(_) => T::Int32,
        V::Float32(_) => T::Float32,
        V::Bool(_) => T::Bool,
        V::String(_) => T::String,
        V::Array(_) => T::Array,
        V::Uint64(_) => T::Uint64,
        V::Int64(_) => T::Int64,
        V::Float64(_) => T::Float64,
    }
}

fn write_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_metadata_value(buf: &mut Vec<u8>, value_type: &T, value: &V) -> Result<()> {
    match (value_type, value) {
        (T::Uint8, V::Uint8(v)) => buf.push(*v),
        (T::Int8, V::Int8(v)) => buf.push(*v as u8),
        (T::Uint16, V::Uint16(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Int16, V::Int16(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Uint32, V::Uint32(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Int32, V::Int32(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Float32, V::Float32(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Bool, V::Bool(v)) => buf.push(u8::from(*v)),
        (T::String, V::String(s)) => write_string(buf, s),
        (T::Uint64, V::Uint64(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Int64, V::Int64(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Float64, V::Float64(v)) => buf.extend_from_slice(&v.to_le_bytes()),
        (T::Array, V::Array(values)) => {
            // GGUF stores the element type explicitly; an empty array uses
            // Uint8 as a harmless placeholder.
            let element_type = values.first().map(value_type_of).unwrap_or(T::Uint8);
            buf.extend_from_slice(&(element_type as u32).to_le_bytes());
            buf.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for item in values {
                write_metadata_value(buf, &element_type, item)?;
            }
        }
        _ => bail!(
            "metadata value {:?} does not match its declared type {:?}",
            value,
            value_type
        ),
    }
    Ok(())
}

fn write_zeros(file: &mut File, mut count: u64) -> Result<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let n = (count as usize).min(ZEROS.len());
        file.write_all(&ZEROS[..n])?;
        count -= n as u64;
    }
    Ok(())
}

/// Write a complete GGUF file with all tensor descriptors and data.
fn write_gguf(
    path: &Path,
    version: u32,
    alignment: u64,
    metadata: &[(String, T, V)],
    tensors: &[OutTensor],
) -> Result<()> {
    // Serialize metadata separately so the header size (and therefore the
    // tensor offsets) can be computed before writing any descriptors.
    let mut metadata_bytes = Vec::new();
    for (key, value_type, value) in metadata {
        write_string(&mut metadata_bytes, key);
        metadata_bytes.extend_from_slice(&(*value_type as u32).to_le_bytes());
        write_metadata_value(&mut metadata_bytes, value_type, value)?;
    }

    let descriptors_len: usize = tensors
        .iter()
        .map(|t| 24 + t.name.len() + 8 * t.dimensions.len())
        .sum();
    let header_end = 24usize + metadata_bytes.len() + descriptors_len;
    let data_offset = align_up(header_end as u64, alignment);

    // Offsets are relative to the first aligned tensor-data byte and each
    // tensor starts on an alignment boundary.
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = data_offset;
    for tensor in tensors {
        offsets.push(cursor - data_offset);
        cursor = align_up(cursor.saturating_add(tensor.data.len() as u64), alignment);
    }

    let mut header = Vec::with_capacity(header_end + alignment as usize);
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&version.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    header.extend_from_slice(&metadata_bytes);
    for (tensor, offset) in tensors.iter().zip(&offsets) {
        write_string(&mut header, &tensor.name);
        header.extend_from_slice(&(tensor.dimensions.len() as u32).to_le_bytes());
        for dim in &tensor.dimensions {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        header.extend_from_slice(&(tensor.tensor_type as u32).to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
    }
    debug_assert_eq!(header.len(), header_end);

    let mut file = File::create(path)?;
    file.write_all(&header)?;
    write_zeros(&mut file, data_offset - header.len() as u64)?;

    let mut cursor = data_offset;
    for (tensor, offset) in tensors.iter().zip(&offsets) {
        debug_assert_eq!(cursor - data_offset, *offset);
        file.write_all(&tensor.data)?;
        let data_end = cursor.saturating_add(tensor.data.len() as u64);
        let next = align_up(data_end, alignment);
        write_zeros(&mut file, next - data_end)?;
        cursor = next;
    }
    file.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use novium_virt_llm::model::gguf::GgufTensorType;
    use novium_virt_llm::model::quant::dequantize;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("nve-gguf-tools-{}-{id}-{tag}", std::process::id()))
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn metadata() -> Vec<(String, T, V)> {
        vec![
            ("general.alignment".into(), T::Uint32, V::Uint32(32)),
            (
                "general.architecture".into(),
                T::String,
                V::String("llama".into()),
            ),
            ("general.name".into(), T::String, V::String("tiny".into())),
            (
                "tokenizer.ggml.tokens".into(),
                T::Array,
                V::Array(vec![
                    V::String("<unk>".into()),
                    V::String("a".into()),
                    V::String("b".into()),
                ]),
            ),
            ("llama.vocab_size".into(), T::Uint32, V::Uint32(3)),
        ]
    }

    #[test]
    fn quant_target_from_str() {
        assert_eq!(QuantTarget::from_str("q8_0").unwrap(), QuantTarget::Q8_0);
        assert_eq!(QuantTarget::from_str("Q4_0").unwrap(), QuantTarget::Q4_0);
        assert_eq!(QuantTarget::from_str("q4k").unwrap(), QuantTarget::Q4K);
        assert_eq!(QuantTarget::from_str("mxfp4").unwrap(), QuantTarget::Mxfp4);
        assert!(QuantTarget::from_str("bogus").is_err());
    }

    #[test]
    fn inspect_and_quantize_roundtrip() {
        let input = temp_path("in.gguf");
        let weights: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37 - 23.0) / 7.0).collect();
        let norm: Vec<f32> = (0..8).map(|i| i as f32 * 0.125).collect();
        let meta = metadata();
        let tensors = vec![
            OutTensor {
                name: "tok_embeddings.weight".into(),
                dimensions: vec![16, 8],
                tensor_type: GgufTensorType::F32,
                data: f32_bytes(&weights),
            },
            OutTensor {
                name: "output_norm.weight".into(),
                dimensions: vec![8],
                tensor_type: GgufTensorType::F32,
                data: f32_bytes(&norm),
            },
        ];
        write_gguf(&input, 3, 32, &meta, &tensors).unwrap();

        let summary = inspect(&input).unwrap();
        assert_eq!(summary.version, 3);
        assert_eq!(summary.tensor_count, 2);
        assert_eq!(summary.total_tensor_bytes, 128 * 4 + 8 * 4);
        assert_eq!(summary.architecture.as_deref(), Some("llama"));
        assert_eq!(summary.vocab_size, Some(3));
        assert!(summary
            .metadata_keys
            .contains(&"general.architecture".to_string()));

        let report = validate(&input).unwrap();
        assert!(report.valid, "{:?}", report.errors);

        let cases: [(QuantTarget, f32); 4] = [
            (QuantTarget::Q8_0, 0.03),
            (QuantTarget::Q4_0, 0.60),
            (QuantTarget::Q4K, 0.60),
            (QuantTarget::Mxfp4, 0.70),
        ];
        for (target, tolerance) in cases {
            let output = temp_path(&format!("{}.gguf", target.as_str()));
            let stats = quantize_file(&input, &output, target).unwrap();
            assert_eq!(stats.tensors, 2);
            assert_eq!(stats.skipped, 1);
            assert!(stats.bytes_out < stats.bytes_in);

            let mut reader = GgufReader::open(&output).unwrap();
            assert_eq!(reader.tensors().len(), 2);
            assert_eq!(reader.metadata().len(), meta.len() + 1);
            assert_eq!(reader.header().version, 3);
            // `GgufMetadataValue` does not implement PartialEq, so compare
            // its stable Debug representation.
            assert_eq!(
                reader
                    .get_metadata("general.quantization_version")
                    .map(|value| format!("{value:?}"))
                    .as_deref(),
                Some("Uint32(1)")
            );
            for (key, _, value) in &meta {
                assert_eq!(
                    reader.get_metadata(key).map(|v| format!("{v:?}")),
                    Some(format!("{value:?}")),
                    "metadata {key}"
                );
            }

            // 1-D tensor kept verbatim as F32.
            let norm_info = reader.find_tensor("output_norm.weight").unwrap().clone();
            assert_eq!(norm_info.tensor_type, GgufTensorType::F32);
            assert_eq!(
                reader.read_tensor_data(&norm_info).unwrap(),
                f32_bytes(&norm)
            );

            // Quantized tensor dequantizes close to the original values.
            let info = reader.find_tensor("tok_embeddings.weight").unwrap().clone();
            assert_eq!(info.tensor_type, target.tensor_type());
            let raw = reader.read_tensor_data(&info).unwrap();
            let restored =
                dequantize(info.tensor_type, &raw, info.num_elements() as usize).unwrap();
            assert_eq!(restored.len(), weights.len());
            let max_error = restored
                .iter()
                .zip(&weights)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error < tolerance,
                "{target}: max error {max_error} >= {tolerance}"
            );

            let out_summary = inspect(&output).unwrap();
            assert_eq!(out_summary.tensor_count, 2);
            assert_eq!(out_summary.architecture.as_deref(), Some("llama"));
            assert!(validate(&output).unwrap().valid);

            std::fs::remove_file(&output).ok();
        }
        std::fs::remove_file(&input).ok();
    }
}
