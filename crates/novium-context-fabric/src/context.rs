//! Named, shareable KV contexts built on top of the paged KV-cache store.
//!
//! Prefix caches in single-instance engines stay local to one process. A
//! [`ContextFabric`] makes KV state a first-class, named object: contexts can
//! be *forked* (blocks shared copy-on-write), *merged* (bytes averaged into a
//! fresh set of blocks), *published* over RDMA/TCP and *subscribed* on another
//! process or machine.

use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, bail, Context as _, Result};
use novium_virt_kvcache::PagedKvStore;

use crate::wire::{decode_block_tag, encode_block_tag};

/// Opaque identifier of a shared context. It doubles as the owning request id
/// in the underlying [`PagedKvStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContextId(pub u64);

/// A named KV context that agents can fork, merge and publish.
#[derive(Debug, Clone)]
pub struct SharedContext {
    pub id: ContextId,
    pub name: String,
    /// Request id whose tables in the store hold this context's blocks.
    pub owner_req_id: u64,
    pub layers: usize,
    pub token_hash: u64,
    /// Number of live handles to this named context.
    pub refs: usize,
}

/// Snapshot of fabric activity counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FabricStats {
    pub contexts: usize,
    /// Distinct physical blocks currently referenced by more than one table.
    pub shared_blocks: usize,
    /// Blocks sent via `publish` since construction.
    pub published: u64,
    /// Blocks imported via `subscribe` since construction.
    pub subscribed: u64,
}

/// The shared context fabric: a block pool plus a name-to-context directory.
#[derive(Debug)]
pub struct ContextFabric {
    store: PagedKvStore,
    contexts: HashMap<String, SharedContext>,
    next_req: u64,
    /// Blocks allocated per layer by `create` and the convenience `subscribe`.
    blocks_per_layer: usize,
    /// Layers assumed by the convenience `subscribe(name, endpoint)`.
    default_layers: usize,
    published: u64,
    subscribed: u64,
}

impl ContextFabric {
    /// Create a fabric with `blocks` physical blocks of `block_size` bytes each.
    ///
    /// Note the `(block_size, blocks)` argument order; the underlying store
    /// takes the reverse order, which this constructor hides.
    pub fn new(block_size: usize, blocks: usize) -> Self {
        Self {
            store: PagedKvStore::new(blocks, block_size),
            contexts: HashMap::new(),
            next_req: 1,
            blocks_per_layer: 1,
            default_layers: 1,
            published: 0,
            subscribed: 0,
        }
    }

    /// Set how many blocks `create` allocates for each layer (builder style).
    pub fn with_blocks_per_layer(mut self, blocks_per_layer: usize) -> Self {
        assert!(blocks_per_layer > 0, "blocks_per_layer must be positive");
        self.blocks_per_layer = blocks_per_layer;
        self
    }

    /// Set the layer count assumed by the two-argument `subscribe` (builder).
    pub fn with_default_layers(mut self, layers: usize) -> Self {
        assert!(layers > 0, "default layers must be positive");
        self.default_layers = layers;
        self
    }

    /// Mutable counterpart of [`Self::with_blocks_per_layer`].
    pub fn set_blocks_per_layer(&mut self, blocks_per_layer: usize) {
        assert!(blocks_per_layer > 0, "blocks_per_layer must be positive");
        self.blocks_per_layer = blocks_per_layer;
    }

    /// Mutable counterpart of [`Self::with_default_layers`].
    pub fn set_default_layers(&mut self, layers: usize) {
        assert!(layers > 0, "default layers must be positive");
        self.default_layers = layers;
    }

    /// Read-only access to the backing store (useful for inspecting blocks).
    pub fn store(&self) -> &PagedKvStore {
        &self.store
    }

    /// Mutable access to the backing store (useful for filling blocks with K/V
    /// data before publishing or forging merge inputs).
    pub fn store_mut(&mut self) -> &mut PagedKvStore {
        &mut self.store
    }

    fn alloc_req(&mut self) -> u64 {
        let id = self.next_req;
        self.next_req += 1;
        id
    }

    /// Create a fresh named context with one reference and all-zero blocks.
    pub fn create(&mut self, name: &str, layers: usize, token_hash: u64) -> Result<ContextId> {
        if layers == 0 {
            bail!("a context must have at least one layer");
        }
        if self.contexts.contains_key(name) {
            bail!("context '{}' already exists", name);
        }

        let req = self.alloc_req();
        for layer in 0..layers {
            if let Err(e) = self
                .store
                .allocate_blocks(req, layer, self.blocks_per_layer)
            {
                let _ = self.store.free_request(req);
                return Err(e)
                    .with_context(|| format!("allocating layer {} for context '{}'", layer, name));
            }
        }

        let ctx = SharedContext {
            id: ContextId(req),
            name: name.to_string(),
            owner_req_id: req,
            layers,
            token_hash,
            refs: 1,
        };
        self.contexts.insert(name.to_string(), ctx);
        tracing::info!(name, req, layers, "created shared context");
        Ok(ContextId(req))
    }

    /// Look up a context by name.
    pub fn get(&self, name: &str) -> Option<&SharedContext> {
        self.contexts.get(name)
    }

    /// Add one more handle to a named context.
    pub fn retain(&mut self, name: &str) -> Result<usize> {
        let ctx = self
            .contexts
            .get_mut(name)
            .ok_or_else(|| anyhow!("context '{}' not found", name))?;
        ctx.refs = ctx
            .refs
            .checked_add(1)
            .ok_or_else(|| anyhow!("context '{}' refcount overflow", name))?;
        Ok(ctx.refs)
    }

    /// Fork `src` into `dst`, sharing every block copy-on-write.
    ///
    /// No block bytes are copied: `PagedKvStore::fork_request` adds a reference
    /// to each physical block, so a later `cow_block` on either context leaves
    /// the other untouched.
    pub fn fork(&mut self, src: &str, dst: &str) -> Result<ContextId> {
        if self.contexts.contains_key(dst) {
            bail!("context '{}' already exists", dst);
        }
        let (src_req, layers, token_hash) = {
            let c = self
                .get(src)
                .ok_or_else(|| anyhow!("source context '{}' not found", src))?;
            (c.owner_req_id, c.layers, c.token_hash)
        };

        let new_req = self.alloc_req();
        if let Err(e) = self.store.fork_request(src_req, new_req) {
            let _ = self.store.free_request(new_req);
            return Err(e).with_context(|| format!("forking '{}' into '{}'", src, dst));
        }

        let ctx = SharedContext {
            id: ContextId(new_req),
            name: dst.to_string(),
            owner_req_id: new_req,
            layers,
            token_hash,
            refs: 1,
        };
        self.contexts.insert(dst.to_string(), ctx);
        tracing::info!(src, dst, req = new_req, "forked shared context");
        Ok(ContextId(new_req))
    }

    /// Drop one handle to a context, freeing its blocks when the count reaches
    /// zero. Forks that still reference those blocks keep them alive because
    /// the store's own per-block refcounts are independent of `SharedContext::refs`.
    pub fn release(&mut self, name: &str) -> Result<()> {
        let (req, refs) = {
            let ctx = self
                .contexts
                .get_mut(name)
                .ok_or_else(|| anyhow!("context '{}' not found", name))?;
            ctx.refs = ctx
                .refs
                .checked_sub(1)
                .ok_or_else(|| anyhow!("context '{}' refcount underflow", name))?;
            (ctx.owner_req_id, ctx.refs)
        };

        if refs == 0 {
            self.store
                .free_request(req)
                .with_context(|| format!("freeing context '{}'", name))?;
            self.contexts.remove(name);
            tracing::info!(name, req, "released shared context (blocks freed)");
        }
        Ok(())
    }

    /// Merge several contexts into a new one named `dst`.
    ///
    /// For every layer, a fresh table is built by sharing a source block and
    /// immediately copy-on-writing it, so the new context owns private blocks.
    /// Each byte of every block is then replaced by the (round-to-nearest)
    /// average of the corresponding bytes in all sources. Source blocks are
    /// only ever read.
    pub fn merge(&mut self, srcs: &[&str], dst: &str) -> Result<ContextId> {
        if srcs.is_empty() {
            bail!("merge requires at least one source context");
        }
        if self.contexts.contains_key(dst) {
            bail!("context '{}' already exists", dst);
        }

        let mut src_reqs = Vec::with_capacity(srcs.len());
        let mut layers = 0usize;
        let mut token_hash = 0u64;
        for (i, &name) in srcs.iter().enumerate() {
            let c = self
                .get(name)
                .ok_or_else(|| anyhow!("source context '{}' not found", name))?;
            if i == 0 {
                layers = c.layers;
            } else if c.layers != layers {
                bail!(
                    "source '{}' has {} layers, expected {}",
                    name,
                    c.layers,
                    layers
                );
            }
            src_reqs.push(c.owner_req_id);
            token_hash ^= c.token_hash;
        }

        let block_bytes = self.store.block_size();
        let new_req = self.alloc_req();
        let result = self.merge_into(src_reqs, new_req, layers, block_bytes);
        if result.is_err() {
            let _ = self.store.free_request(new_req);
        }
        result?;

        let ctx = SharedContext {
            id: ContextId(new_req),
            name: dst.to_string(),
            owner_req_id: new_req,
            layers,
            token_hash,
            refs: 1,
        };
        self.contexts.insert(dst.to_string(), ctx);
        tracing::info!(dst, req = new_req, sources = srcs.len(), "merged contexts");
        Ok(ContextId(new_req))
    }

    /// Body of `merge`, kept separate so failures can free the partial request.
    fn merge_into(
        &mut self,
        src_reqs: Vec<u64>,
        new_req: u64,
        layers: usize,
        block_bytes: usize,
    ) -> Result<()> {
        for layer in 0..layers {
            let count = self
                .store
                .tables
                .get(&(src_reqs[0], layer))
                .map(|t| t.len())
                .ok_or_else(|| anyhow!("source request {} missing layer {}", src_reqs[0], layer))?;
            for &req in &src_reqs[1..] {
                let other = self
                    .store
                    .tables
                    .get(&(req, layer))
                    .map(|t| t.len())
                    .ok_or_else(|| anyhow!("source request {} missing layer {}", req, layer))?;
                if other != count {
                    bail!(
                        "source block-count mismatch at layer {}: {} vs {}",
                        layer,
                        count,
                        other
                    );
                }
            }

            // Share + CoW gives us private copies of the first source's data.
            for pos in 0..count {
                self.store
                    .share_block(src_reqs[0], layer, pos, new_req, layer)
                    .with_context(|| format!("sharing layer {} block {} for merge", layer, pos))?;
                self.store
                    .cow_block(new_req, layer, pos)
                    .with_context(|| format!("copy-on-writing layer {} block {}", layer, pos))?;
            }

            // Average every byte across the sources into the private blocks.
            let n = src_reqs.len() as u32;
            for pos in 0..count {
                let mut sums = vec![0u32; block_bytes];
                for &req in &src_reqs {
                    let block = self
                        .store
                        .get_block(req, layer, pos)
                        .ok_or_else(|| anyhow!("missing source block {}/{}", layer, pos))?;
                    if block.data.len() != block_bytes {
                        bail!(
                            "block byte-length mismatch: expected {}, source has {}",
                            block_bytes,
                            block.data.len()
                        );
                    }
                    for (dst, &byte) in sums.iter_mut().zip(block.data.iter()) {
                        *dst += byte as u32;
                    }
                }
                let averaged: Vec<u8> = sums.iter().map(|&sum| ((sum + n / 2) / n) as u8).collect();
                let target = self
                    .store
                    .get_block_mut(new_req, layer, pos)
                    .ok_or_else(|| anyhow!("missing merge target {}/{}", layer, pos))?;
                target.data = averaged;
            }
        }
        Ok(())
    }

    /// Publish every block of `name` to an RDMA/TCP endpoint.
    ///
    /// Each block is sent as its own framed message via
    /// `novium_virt_rdma::send_kv_block`, tagged with
    /// `layer * 1_000_000 + position`. Returns the number of payload bytes sent.
    pub fn publish(&mut self, name: &str, endpoint: &str) -> Result<usize> {
        let ctx = self
            .get(name)
            .ok_or_else(|| anyhow!("context '{}' not found", name))?
            .clone();

        // Snapshot the blocks so we don't hold a store borrow across I/O.
        let mut frames = Vec::new();
        for layer in 0..ctx.layers {
            let count = self
                .store
                .tables
                .get(&(ctx.owner_req_id, layer))
                .map(|t| t.len())
                .unwrap_or(0);
            for pos in 0..count {
                let data = self
                    .store
                    .get_block(ctx.owner_req_id, layer, pos)
                    .ok_or_else(|| anyhow!("missing block {}/{} for '{}'", layer, pos, name))?
                    .data
                    .clone();
                frames.push((encode_block_tag(layer, pos), data));
            }
        }

        let mut bytes = 0usize;
        for (tag, data) in &frames {
            novium_virt_rdma::send_kv_block(endpoint, ctx.owner_req_id, *tag, data)?;
            bytes += data.len();
        }
        self.published += frames.len() as u64;
        tracing::info!(
            name,
            endpoint,
            blocks = frames.len(),
            bytes,
            "published context"
        );
        Ok(bytes)
    }

    /// Subscribe to a context, using the fabric's configured layer count and
    /// blocks-per-layer (see [`Self::with_default_layers`] /
    /// [`Self::with_blocks_per_layer`]).
    ///
    /// # Blocking semantics
    /// Every `recv_kv_block` opens a fresh TCP connection and blocks until one
    /// complete frame arrives — there is no timeout. The subscriber therefore
    /// opens exactly `layers * blocks_per_layer` connections and will hang if
    /// the publisher sends fewer blocks. Both counts must match the publisher;
    /// use [`Self::subscribe_with`] to pass them explicitly (e.g. from a
    /// `ContextManifest`), and size your block pool accordingly.
    pub fn subscribe(&mut self, name: &str, endpoint: &str) -> Result<ContextId> {
        let layers = self.default_layers;
        let blocks_per_layer = self.blocks_per_layer;
        self.subscribe_with(name, endpoint, layers, blocks_per_layer)
    }

    /// Flexible form of [`Self::subscribe`]: the caller supplies the expected
    /// layer/block counts, which can be discovered from a
    /// [`ContextManifest`](crate::registry::ContextManifest).
    pub fn subscribe_with(
        &mut self,
        name: &str,
        endpoint: &str,
        layers: usize,
        blocks_per_layer: usize,
    ) -> Result<ContextId> {
        if layers == 0 || blocks_per_layer == 0 {
            bail!("layers and blocks_per_layer must both be positive");
        }
        if self.contexts.contains_key(name) {
            bail!("context '{}' already exists", name);
        }
        let expected = layers
            .checked_mul(blocks_per_layer)
            .ok_or_else(|| anyhow!("layer/block count overflow"))?;

        let new_req = self.alloc_req();
        let result =
            self.import_blocks(name, endpoint, new_req, layers, blocks_per_layer, expected);
        if result.is_err() {
            let _ = self.store.free_request(new_req);
        }
        result?;

        // Derive a content hash from the received layer-0 blocks when possible.
        let token_hash = self
            .store
            .hash_blocks(new_req, 0, 0, blocks_per_layer)
            .unwrap_or(0);
        let ctx = SharedContext {
            id: ContextId(new_req),
            name: name.to_string(),
            owner_req_id: new_req,
            layers,
            token_hash,
            refs: 1,
        };
        self.contexts.insert(name.to_string(), ctx);
        self.subscribed += expected as u64;
        tracing::info!(name, endpoint, blocks = expected, "subscribed context");
        Ok(ContextId(new_req))
    }

    fn import_blocks(
        &mut self,
        name: &str,
        endpoint: &str,
        new_req: u64,
        layers: usize,
        blocks_per_layer: usize,
        expected: usize,
    ) -> Result<()> {
        for layer in 0..layers {
            self.store
                .allocate_blocks(new_req, layer, blocks_per_layer)
                .with_context(|| format!("allocating import space for '{}'", name))?;
        }

        for _ in 0..expected {
            let (publisher_req, tag, data) = novium_virt_rdma::recv_kv_block(endpoint)
                .with_context(|| format!("receiving KV block for '{}'", name))?;
            let (layer, pos) = decode_block_tag(tag)?;
            if layer >= layers || pos >= blocks_per_layer {
                bail!(
                    "received block tag {} (layer {}, pos {}) outside {}/{}",
                    tag,
                    layer,
                    pos,
                    layers,
                    blocks_per_layer
                );
            }
            let block = self
                .store
                .get_block_mut(new_req, layer, pos)
                .ok_or_else(|| anyhow!("missing import block {}/{}", layer, pos))?;
            if block.data.len() != data.len() {
                bail!(
                    "block {}/{} byte-length mismatch: expected {}, got {}",
                    layer,
                    pos,
                    block.data.len(),
                    data.len()
                );
            }
            block.data.copy_from_slice(&data);
            tracing::debug!(
                name,
                publisher_req,
                layer,
                pos,
                bytes = data.len(),
                "imported KV block"
            );
        }
        Ok(())
    }

    /// Snapshot of fabric counters.
    pub fn stats(&self) -> FabricStats {
        let mut seen = HashSet::new();
        let mut shared_blocks = 0usize;
        for (key, table) in &self.store.tables {
            for pos in 0..table.len() {
                let idx = table.get(pos).expect("table length checked");
                if !seen.insert(idx) {
                    continue;
                }
                if let Some(block) = self.store.get_block(key.0, key.1, pos) {
                    if block.ref_count > 1 {
                        shared_blocks += 1;
                    }
                }
            }
        }
        FabricStats {
            contexts: self.contexts.len(),
            shared_blocks,
            published: self.published,
            subscribed: self.subscribed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{decode_kv_frame, encode_kv_frame};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    fn fabric(block_size: usize, blocks: usize, bpl: usize) -> ContextFabric {
        ContextFabric::new(block_size, blocks).with_blocks_per_layer(bpl)
    }

    fn req_of(f: &ContextFabric, name: &str) -> u64 {
        f.get(name).unwrap().owner_req_id
    }

    fn fill(f: &mut ContextFabric, name: &str, layer: usize, pos: usize, byte: u8) {
        let req = req_of(f, name);
        f.store_mut()
            .get_block_mut(req, layer, pos)
            .unwrap()
            .data
            .fill(byte);
    }

    fn byte_at(f: &ContextFabric, name: &str, layer: usize, pos: usize, i: usize) -> u8 {
        let req = req_of(f, name);
        f.store().get_block(req, layer, pos).unwrap().data[i]
    }

    fn refcount(f: &ContextFabric, name: &str, layer: usize, pos: usize) -> u32 {
        let req = req_of(f, name);
        f.store().get_block(req, layer, pos).unwrap().ref_count
    }

    // -- framed TCP helpers mirroring the RDMA wire format -------------------

    fn recv_frame(stream: &mut TcpStream) -> Vec<u8> {
        let mut len_buf = [0u8; 8];
        stream.read_exact(&mut len_buf).unwrap();
        let len = u64::from_le_bytes(len_buf) as usize;
        let mut frame = vec![0u8; len];
        stream.read_exact(&mut frame).unwrap();
        frame
    }

    fn send_frame(stream: &mut TcpStream, frame: &[u8]) {
        stream
            .write_all(&(frame.len() as u64).to_le_bytes())
            .unwrap();
        stream.write_all(frame).unwrap();
        stream.flush().unwrap();
    }

    #[test]
    fn create_get_and_stats() {
        let mut f = fabric(32, 8, 2);
        let a = f.create("a", 3, 0x1234).unwrap();
        let b = f.create("b", 1, 0x5678).unwrap();
        assert_ne!(a, b);
        assert_eq!(f.get("a").unwrap().id, a);
        assert_eq!(f.get("a").unwrap().layers, 3);
        assert_eq!(f.get("a").unwrap().token_hash, 0x1234);
        assert_eq!(f.get("a").unwrap().refs, 1);
        assert!(f.get("missing").is_none());
        let st = f.stats();
        assert_eq!(st.contexts, 2);
        assert_eq!(st.shared_blocks, 0);
        assert_eq!(st.published, 0);
        assert_eq!(st.subscribed, 0);
        // 3 layers * 2 blocks + 1 layer * 2 blocks = 8 blocks allocated.
        assert_eq!(f.store().free_count(), 0);
        assert!(f.create("a", 1, 0).is_err());
        assert!(f.create("c", 0, 0).is_err());
    }

    #[test]
    fn fork_shares_data_without_duplication_until_write() {
        let mut f = fabric(64, 8, 1);
        f.create("src", 1, 9).unwrap();
        fill(&mut f, "src", 0, 0, 10);
        let free_before = f.store().free_count();
        let block_before = req_of(&f, "src");
        let src_phys = f
            .store()
            .tables
            .get(&(block_before, 0))
            .unwrap()
            .get(0)
            .unwrap();

        f.fork("src", "fork").unwrap();
        // No new blocks allocated; the physical block is merely shared.
        assert_eq!(f.store().free_count(), free_before);
        assert_eq!(refcount(&f, "src", 0, 0), 2);
        assert_eq!(byte_at(&f, "fork", 0, 0, 0), 10);
        assert_eq!(f.stats().shared_blocks, 1);
        assert_eq!(f.get("fork").unwrap().token_hash, 9);

        // A copy-on-write on the fork must not disturb the source.
        let fork_req = req_of(&f, "fork");
        let new_idx = f.store_mut().cow_block(fork_req, 0, 0).unwrap();
        assert_ne!(new_idx, src_phys);
        fill(&mut f, "fork", 0, 0, 99);
        assert_eq!(byte_at(&f, "src", 0, 0, 0), 10);
        assert_eq!(byte_at(&f, "fork", 0, 0, 0), 99);
        assert_eq!(refcount(&f, "src", 0, 0), 1);
        assert_eq!(f.stats().shared_blocks, 0);
        assert_eq!(block_before, req_of(&f, "src"));
        assert!(f.fork("missing", "x").is_err());
    }

    #[test]
    fn merge_averages_bytes_and_leaves_sources_untouched() {
        let mut f = fabric(16, 16, 1);
        f.create("s1", 1, 0b0001).unwrap();
        f.create("s2", 1, 0b0010).unwrap();
        f.create("s3", 1, 0b0100).unwrap();
        fill(&mut f, "s1", 0, 0, 10);
        fill(&mut f, "s2", 0, 0, 20);
        fill(&mut f, "s3", 0, 0, 21);
        let r1 = refcount(&f, "s1", 0, 0);
        let r2 = refcount(&f, "s2", 0, 0);

        let merged = f.merge(&["s1", "s2"], "m").unwrap();
        assert_eq!(f.get("m").unwrap().id, merged);
        // (10 + 20) / 2 = 15
        assert_eq!(byte_at(&f, "m", 0, 0, 0), 15);
        assert_eq!(byte_at(&f, "s1", 0, 0, 0), 10);
        assert_eq!(byte_at(&f, "s2", 0, 0, 0), 20);
        assert_eq!(refcount(&f, "s1", 0, 0), r1);
        assert_eq!(refcount(&f, "s2", 0, 0), r2);
        assert_eq!(f.get("m").unwrap().token_hash, 0b0011); // XOR

        // Three sources, round-to-nearest: (10+20+21)/3 = 17.
        f.merge(&["s1", "s2", "s3"], "m3").unwrap();
        assert_eq!(byte_at(&f, "m3", 0, 0, 0), 17);
        assert!(f.merge(&[], "bad").is_err());
        assert!(f.merge(&["s1", "missing"], "bad").is_err());
    }

    #[test]
    fn release_decrements_refs_and_frees_at_zero() {
        let mut f = fabric(32, 4, 1);
        f.create("a", 1, 0).unwrap();
        assert_eq!(f.retain("a").unwrap(), 2);
        assert_eq!(f.retain("a").unwrap(), 3);
        f.release("a").unwrap();
        f.release("a").unwrap();
        assert!(f.get("a").is_some()); // still one handle
        assert_eq!(f.store().free_count(), 3);
        f.release("a").unwrap();
        assert!(f.get("a").is_none());
        assert_eq!(f.store().free_count(), 4);
        assert!(f.release("a").is_err());

        // A fork keeps the shared block alive after the source is released.
        f.create("src", 1, 0).unwrap();
        fill(&mut f, "src", 0, 0, 42);
        f.fork("src", "cp").unwrap();
        assert_eq!(f.store().free_count(), 3);
        f.release("src").unwrap();
        assert_eq!(f.store().free_count(), 3);
        assert_eq!(byte_at(&f, "cp", 0, 0, 0), 42);
        f.release("cp").unwrap();
        assert_eq!(f.store().free_count(), 4);
    }

    #[test]
    fn publish_subscribe_wire_format_over_loopback() {
        let mut publisher = fabric(32, 8, 2);
        publisher.create("a", 1, 0xabcd).unwrap();
        fill(&mut publisher, "a", 0, 0, 3);
        fill(&mut publisher, "a", 0, 1, 7);

        // --- publish: accept one connection per block, decode each frame ---
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
        let sink = thread::spawn(move || {
            let mut got = Vec::new();
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                got.push(decode_kv_frame(&recv_frame(&mut stream)).unwrap());
            }
            got
        });

        let bytes = publisher.publish("a", &addr).unwrap();
        assert_eq!(bytes, 64); // 2 blocks * 32 bytes
        let got = sink.join().unwrap();
        let req = req_of(&publisher, "a");
        let mut seen = HashSet::new();
        for (wire_req, tag, data) in got {
            assert_eq!(wire_req, req);
            let (layer, pos) = decode_block_tag(tag).unwrap();
            assert_eq!(layer, 0);
            assert_eq!(data, vec![if pos == 0 { 3 } else { 7 }; 32]);
            assert!(seen.insert(pos));
        }
        assert_eq!(seen, HashSet::from([0, 1]));
        assert_eq!(publisher.stats().published, 2);

        // --- subscribe: serve one frame per connection back to the fabric ---
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
        let frames = vec![
            encode_kv_frame(999, encode_block_tag(0, 0), &vec![11u8; 32]),
            encode_kv_frame(999, encode_block_tag(0, 1), &vec![22u8; 32]),
        ];
        let source = thread::spawn(move || {
            for frame in frames {
                let (mut stream, _) = listener.accept().unwrap();
                send_frame(&mut stream, &frame);
            }
        });

        let id = publisher.subscribe_with("b", &addr, 1, 2).unwrap();
        source.join().unwrap();
        assert_eq!(publisher.get("b").unwrap().id, id);
        assert_eq!(byte_at(&publisher, "b", 0, 0, 5), 11);
        assert_eq!(byte_at(&publisher, "b", 0, 1, 5), 22);
        assert_eq!(publisher.stats().subscribed, 2);
        assert_eq!(publisher.stats().contexts, 2);
    }
}
