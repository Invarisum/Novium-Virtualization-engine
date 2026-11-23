//! KV-cache compression: f16→fp8/int8/int4/nvfp4 block compression.
//! Transparent compress-on-write, decompress-on-read wrapping PagedKvStore.

pub mod compressed_store;
pub mod formats;

pub use compressed_store::CompressedKvStore;
pub use formats::{compressor_by_name, CompressionFormat, KvCompressor};
