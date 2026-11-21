//! Cross-process discovery for shared contexts.
//!
//! A [`ContextFabric`] owns the actual KV blocks; a [`ContextRegistry`] only
//! stores the small, serializable *description* of a published context so a
//! subscriber on another machine knows how many layers/blocks to expect before
//! it starts calling `recv_kv_block` (which blocks until a frame arrives).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Serializable description of a published context.
///
/// Ship this to a subscriber (via any transport) so it can size its receive
/// loop with `subscribe_with(name, endpoint, manifest.layers,
/// manifest.blocks_per_layer)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextManifest {
    pub name: String,
    pub owner_req_id: u64,
    pub layers: usize,
    pub blocks_per_layer: usize,
    pub token_hash: u64,
    /// `host:port` of the RDMA/TCP endpoint that publishes the blocks.
    pub endpoint: String,
}

/// A named directory of manifests, keyed by context name.
#[derive(Debug, Default)]
pub struct ContextRegistry {
    manifests: HashMap<String, ContextManifest>,
}

impl ContextRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace a manifest. Returns the previous entry, if any.
    pub fn register(&mut self, manifest: ContextManifest) -> Option<ContextManifest> {
        self.manifests.insert(manifest.name.clone(), manifest)
    }

    pub fn get(&self, name: &str) -> Option<&ContextManifest> {
        self.manifests.get(name)
    }

    pub fn remove(&mut self, name: &str) -> Option<ContextManifest> {
        self.manifests.remove(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.manifests.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.manifests.len()
    }

    pub fn is_empty(&self) -> bool {
        self.manifests.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(name: &str) -> ContextManifest {
        ContextManifest {
            name: name.to_string(),
            owner_req_id: 7,
            layers: 4,
            blocks_per_layer: 2,
            token_hash: 0xdead_beef,
            endpoint: "127.0.0.1:9999".to_string(),
        }
    }

    #[test]
    fn register_lookup_remove() {
        let mut reg = ContextRegistry::new();
        assert!(reg.is_empty());
        assert!(reg.register(manifest("ctx")).is_none());
        assert_eq!(reg.len(), 1);
        assert_eq!(reg.get("ctx").unwrap().layers, 4);
        assert!(reg.names().any(|n| n == "ctx"));
        let old = reg.register(ContextManifest {
            blocks_per_layer: 8,
            ..manifest("ctx")
        });
        assert_eq!(old.unwrap().blocks_per_layer, 2);
        assert_eq!(reg.remove("ctx").unwrap().token_hash, 0xdead_beef);
        assert!(reg.is_empty());
    }
}
