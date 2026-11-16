//! KV-cache compression: f16→fp8/int8/int4/nvfp4 block compression.
//! Transparent compress-on-write, decompress-on-read wrapping PagedKvStore.

pub mod formats;
pub mod compressed_store;

pub use formats::CompressionFormat;
pub use compressed_store::CompressedKvStore;
