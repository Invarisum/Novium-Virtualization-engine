//! GGUF format parser with zero-copy mmap integration.
//! Supports GGUF v2/v3, all standard metadata types, and lazy tensor loading.

pub use super::TokenizerSpec;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_VERSION_V2: u32 = 2;
const GGUF_VERSION_V3: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgufMetadataValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufMetadataValueType {
    fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::Uint8,
            1 => Self::Int8,
            2 => Self::Uint16,
            3 => Self::Int16,
            4 => Self::Uint32,
            5 => Self::Int32,
            6 => Self::Float32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::Uint64,
            11 => Self::Int64,
            12 => Self::Float64,
            _ => return None,
        })
    }

    #[allow(dead_code)]
    fn size(&self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 => 8,
            Self::String | Self::Array => 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GgufMetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufMetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgufTensorType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q4_2 = 4,
    Q4_3 = 5,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2Xxs = 16,
    IQ2Xs = 17,
    IQ3Xxs = 18,
    IQ1S = 19,
    IQ4Nl = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    Bf16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8E4M3 = 43,
}

impl GgufTensorType {
    #[allow(non_upper_case_globals)]
    pub const Mxfp4: Self = Self::MXFP4;
    #[allow(non_upper_case_globals)]
    pub const Nvfp4: Self = Self::NVFP4;
    #[allow(non_upper_case_globals)]
    pub const Tq1_0: Self = Self::TQ1_0;
    #[allow(non_upper_case_globals)]
    pub const Tq2_0: Self = Self::TQ2_0;
    #[allow(non_upper_case_globals)]
    pub const F8E4m3: Self = Self::F8E4M3;

    fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            4 => Self::Q4_2,
            5 => Self::Q4_3,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2Xxs,
            17 => Self::IQ2Xs,
            18 => Self::IQ3Xxs,
            19 => Self::IQ1S,
            20 => Self::IQ4Nl,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::Bf16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            40 => Self::NVFP4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            43 => Self::F8E4M3,
            _ => return None,
        })
    }

    /// Number of elements represented by one block.
    pub(crate) fn block_size(&self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::Bf16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64
            | Self::F8E4M3 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q4_2
            | Self::Q4_3
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4Nl
            | Self::MXFP4 => 32,
            Self::Q2_0 | Self::NVFP4 => 64,
            Self::Q1_0 => 128,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ2Xxs
            | Self::IQ2Xs
            | Self::IQ2S
            | Self::IQ3Xxs
            | Self::IQ3S
            | Self::IQ1S
            | Self::IQ1M
            | Self::IQ4Xs
            | Self::TQ1_0
            | Self::TQ2_0 => 256,
        }
    }

    /// Byte size of one block (one element for unquantized types).
    pub(crate) fn bytes_per_block(&self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::I8 | Self::F8E4M3 => 1,
            Self::I64 | Self::F64 => 8,
            Self::Q4_0 | Self::IQ4Nl | Self::Q1_0 | Self::Q2_0 => 18,
            Self::MXFP4 => 17,
            Self::NVFP4 => 36,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
            Self::Q4_1 => 20,
            Self::Q4_2 | Self::Q4_3 => 16,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::IQ2Xxs => 66,
            Self::IQ2Xs => 74,
            Self::IQ2S => 82,
            Self::IQ3Xxs => 98,
            Self::IQ3S => 110,
            Self::IQ1S => 50,
            Self::IQ1M => 56,
            Self::IQ4Xs => 136,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub tensor_type: GgufTensorType,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> u64 {
        self.dimensions.iter().product()
    }

    pub fn byte_size(&self) -> u64 {
        let block = self.tensor_type.block_size() as u64;
        let n_blocks = (self.num_elements() + block - 1) / block;
        n_blocks * self.tensor_type.bytes_per_block() as u64
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufMetadata {
    pub key: String,
    pub value_type: GgufMetadataValueType,
    pub value: GgufMetadataValue,
}

pub struct GgufReader {
    file: File,
    header: GgufHeader,
    metadata: HashMap<String, GgufMetadataValue>,
    tensors: Vec<GgufTensorInfo>,
    data_offset: u64,
}

impl GgufReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(&path)
            .with_context(|| format!("failed to open {}", path.as_ref().display()))?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            anyhow::bail!("not a GGUF file (bad magic: {:?})", magic);
        }
        let mut version_buf = [0u8; 4];
        file.read_exact(&mut version_buf)?;
        let version = u32::from_le_bytes(version_buf);
        if version != GGUF_VERSION_V2 && version != GGUF_VERSION_V3 {
            anyhow::bail!("unsupported GGUF version: {}", version);
        }
        let mut tensor_count_buf = [0u8; 8];
        file.read_exact(&mut tensor_count_buf)?;
        let tensor_count = u64::from_le_bytes(tensor_count_buf);
        let mut metadata_count_buf = [0u8; 8];
        file.read_exact(&mut metadata_count_buf)?;
        let metadata_kv_count = u64::from_le_bytes(metadata_count_buf);
        let header = GgufHeader {
            version,
            tensor_count,
            metadata_kv_count,
        };
        let mut metadata = HashMap::new();
        for _ in 0..metadata_kv_count {
            let key = read_string(&mut file)?;
            let mut vt_buf = [0u8; 4];
            file.read_exact(&mut vt_buf)?;
            let value_type = GgufMetadataValueType::from_u32(u32::from_le_bytes(vt_buf))
                .context("unknown metadata value type")?;
            let value = read_metadata_value(&mut file, value_type)?;
            metadata.insert(key, value);
        }
        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_string(&mut file)?;
            let mut ndims_buf = [0u8; 4];
            file.read_exact(&mut ndims_buf)?;
            let ndims = u32::from_le_bytes(ndims_buf) as usize;
            let mut dimensions = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                let mut dim_buf = [0u8; 8];
                file.read_exact(&mut dim_buf)?;
                dimensions.push(u64::from_le_bytes(dim_buf));
            }
            let mut tt_buf = [0u8; 4];
            file.read_exact(&mut tt_buf)?;
            let tensor_type = GgufTensorType::from_u32(u32::from_le_bytes(tt_buf))
                .context("unknown tensor type")?;
            let mut offset_buf = [0u8; 8];
            file.read_exact(&mut offset_buf)?;
            let offset = u64::from_le_bytes(offset_buf);
            tensors.push(GgufTensorInfo {
                name,
                dimensions,
                tensor_type,
                offset,
            });
        }
        // Tensor data begins at the first `general.alignment` boundary after the header.
        let alignment = match metadata.get("general.alignment") {
            Some(GgufMetadataValue::Uint32(v)) => *v as u64,
            Some(GgufMetadataValue::Uint64(v)) => *v,
            Some(GgufMetadataValue::Int32(v)) if *v > 0 => *v as u64,
            _ => 32,
        }
        .max(1);
        let pos = file.stream_position()?;
        let data_offset = (pos + alignment - 1) / alignment * alignment;
        Ok(Self {
            file,
            header,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn header(&self) -> &GgufHeader {
        &self.header
    }

    pub fn metadata(&self) -> &HashMap<String, GgufMetadataValue> {
        &self.metadata
    }

    pub fn tensors(&self) -> &[GgufTensorInfo] {
        &self.tensors
    }

    pub fn get_metadata(&self, key: &str) -> Option<&GgufMetadataValue> {
        self.metadata.get(key)
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn read_tensor_data(&mut self, tensor: &GgufTensorInfo) -> Result<Vec<u8>> {
        let size = tensor.byte_size() as usize;
        let mut buf = vec![0u8; size];
        self.file
            .seek(SeekFrom::Start(self.data_offset + tensor.offset))?;
        self.file.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn find_tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn read_string(file: &mut File) -> Result<String> {
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let len = u64::from_le_bytes(len_buf) as usize;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(String::from_utf8(buf)?)
}

fn read_metadata_value(
    file: &mut File,
    value_type: GgufMetadataValueType,
) -> Result<GgufMetadataValue> {
    Ok(match value_type {
        GgufMetadataValueType::Uint8 => {
            let mut buf = [0u8; 1];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Uint8(buf[0])
        }
        GgufMetadataValueType::Int8 => {
            let mut buf = [0u8; 1];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Int8(buf[0] as i8)
        }
        GgufMetadataValueType::Uint16 => {
            let mut buf = [0u8; 2];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Uint16(u16::from_le_bytes(buf))
        }
        GgufMetadataValueType::Int16 => {
            let mut buf = [0u8; 2];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Int16(i16::from_le_bytes(buf))
        }
        GgufMetadataValueType::Uint32 => {
            let mut buf = [0u8; 4];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Uint32(u32::from_le_bytes(buf))
        }
        GgufMetadataValueType::Int32 => {
            let mut buf = [0u8; 4];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Int32(i32::from_le_bytes(buf))
        }
        GgufMetadataValueType::Float32 => {
            let mut buf = [0u8; 4];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Float32(f32::from_le_bytes(buf))
        }
        GgufMetadataValueType::Bool => {
            let mut buf = [0u8; 1];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Bool(buf[0] != 0)
        }
        GgufMetadataValueType::String => GgufMetadataValue::String(read_string(file)?),
        GgufMetadataValueType::Uint64 => {
            let mut buf = [0u8; 8];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Uint64(u64::from_le_bytes(buf))
        }
        GgufMetadataValueType::Int64 => {
            let mut buf = [0u8; 8];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Int64(i64::from_le_bytes(buf))
        }
        GgufMetadataValueType::Float64 => {
            let mut buf = [0u8; 8];
            file.read_exact(&mut buf)?;
            GgufMetadataValue::Float64(f64::from_le_bytes(buf))
        }
        GgufMetadataValueType::Array => {
            let mut vt_buf = [0u8; 4];
            file.read_exact(&mut vt_buf)?;
            let elem_type = GgufMetadataValueType::from_u32(u32::from_le_bytes(vt_buf))
                .context("unknown array element type")?;
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)?;
            let len = u64::from_le_bytes(len_buf) as usize;
            let mut elems = Vec::with_capacity(len);
            for _ in 0..len {
                elems.push(read_metadata_value(file, elem_type)?);
            }
            GgufMetadataValue::Array(elems)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gguf_magic() {
        assert_eq!(GGUF_MAGIC, b"GGUF");
    }

    #[test]
    fn test_metadata_value_type_size() {
        assert_eq!(GgufMetadataValueType::Uint8.size(), 1);
        assert_eq!(GgufMetadataValueType::Float32.size(), 4);
        assert_eq!(GgufMetadataValueType::Float64.size(), 8);
    }

    #[test]
    fn test_tensor_type_block_size() {
        assert_eq!(GgufTensorType::F32.block_size(), 1);
        assert_eq!(GgufTensorType::Q4_0.block_size(), 32);
        assert_eq!(GgufTensorType::Q8_0.block_size(), 32);
        assert_eq!(GgufTensorType::Q4K.block_size(), 256);
    }

    #[test]
    fn test_new_type_ids_and_sizes() {
        let cases = [
            (GgufTensorType::TQ1_0, 34, 256, 54),
            (GgufTensorType::TQ2_0, 35, 256, 66),
            (GgufTensorType::MXFP4, 39, 32, 17),
            (GgufTensorType::NVFP4, 40, 64, 36),
            (GgufTensorType::Q1_0, 41, 128, 18),
            (GgufTensorType::Q2_0, 42, 64, 18),
            (GgufTensorType::F8E4M3, 43, 1, 1),
        ];
        for (t, id, bs, bb) in cases {
            assert_eq!(t as u32, id, "{t:?}");
            assert_eq!(GgufTensorType::from_u32(id), Some(t));
            assert_eq!(t.block_size(), bs, "{t:?}");
            assert_eq!(t.bytes_per_block(), bb, "{t:?}");
        }
    }

    #[test]
    fn test_tensor_info_num_elements() {
        let tensor = GgufTensorInfo {
            name: "test".into(),
            dimensions: vec![2, 3, 4],
            tensor_type: GgufTensorType::F32,
            offset: 0,
        };
        assert_eq!(tensor.num_elements(), 24);
        assert_eq!(tensor.byte_size(), 96);
    }

    #[test]
    fn test_quantized_byte_size() {
        let tensor = GgufTensorInfo {
            name: "test".into(),
            dimensions: vec![256],
            tensor_type: GgufTensorType::Q4K,
            offset: 0,
        };
        assert_eq!(tensor.byte_size(), 144);
        let tensor = GgufTensorInfo {
            name: "test".into(),
            dimensions: vec![33],
            tensor_type: GgufTensorType::Q4_0,
            offset: 0,
        };
        assert_eq!(tensor.byte_size(), 2 * 18);
    }
}
