//! # novium-context-fabric
//!
//! NVE's shared context fabric: named KV contexts that agents can fork, merge
//! and publish across processes and machines.
//!
//! Prefix caches in single-instance engines are local. Here KV state is a first-class,
//! shareable object: a [`ContextFabric`] owns a paged block pool plus a
//! name-to-context directory. [`ContextId`]s identify contexts,
//! [`SharedContext`] records their shape and handle count, and
//! [`FabricStats`] reports sharing/publishing activity.
//!
//! ```
//! use novium_context_fabric::{ContextFabric, ContextId};
//!
//! let mut fabric = ContextFabric::new(/* block_size */ 128, /* blocks */ 16)
//!     .with_blocks_per_layer(2);
//! let id: ContextId = fabric.create("prefix", 4, 0x1234).unwrap();
//! assert_eq!(fabric.get("prefix").unwrap().id, id);
//! let fork = fabric.fork("prefix", "branch").unwrap();
//! assert_ne!(fork, id);
//! fabric.release("branch").unwrap();
//! fabric.release("prefix").unwrap();
//! ```

pub mod context;
pub mod registry;
pub mod wire;

pub use context::{ContextFabric, ContextId, FabricStats, SharedContext};
pub use registry::{ContextManifest, ContextRegistry};
pub use wire::{
    decode_block_tag, decode_kv_frame, encode_block_tag, encode_kv_frame, KV_HEADER_LEN,
    LAYER_TAG_STRIDE,
};
