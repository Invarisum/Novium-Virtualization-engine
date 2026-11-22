//! RAG dataset injection: prefill a corpus once, inject its KV directly.
//!
//! Documents are prefilled into a dedicated request and archived as compressed
//! warm KV snapshots (Q8_0). At query time the most lexically relevant
//! documents' KV is injected into a live request at a chosen position — no
//! re-prefill of the corpus, no embedding model required.
//!
//! This is intentionally dependency-free: retrieval uses token-frequency
//! overlap, which is deterministic and needs no external embedding service.
//! A future embedding-backed retriever can replace `score` without changing
//! the injection path.

use crate::engine::InferenceEngine;
use anyhow::{anyhow, Result};
use novium_virt_kvcache::warm::{self, WarmCodec, WarmFilter, WarmSnapshot};
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct Document {
    name: String,
    tokens: Vec<u32>,
    snapshot: WarmSnapshot,
}

/// An in-memory RAG corpus backed by warm KV snapshots.
#[derive(Debug, Default)]
pub struct RagStore {
    docs: Vec<Document>,
    next_req: u64,
}

impl RagStore {
    pub fn new() -> Self {
        Self {
            docs: Vec::new(),
            next_req: 1_000_000_000,
        }
    }

    /// Prefill `text` into a fresh request and archive its KV. Returns the
    /// document index. The temporary request's live KV is freed immediately;
    /// only the compressed snapshot is retained.
    pub fn add_text(
        &mut self,
        engine: &mut InferenceEngine,
        name: &str,
        text: &str,
    ) -> Result<usize> {
        let tokens = engine.tokenizer.encode(text);
        if tokens.is_empty() {
            return Err(anyhow!("empty RAG document: {name}"));
        }
        let req = self.next_req;
        self.next_req += 1;

        engine.prefill_tokens(&tokens, 0, req)?;

        let cfg = engine.model.config();
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let snap = warm::archive(
            &engine.kv_store,
            req,
            kv_dim,
            WarmFilter::All,
            WarmCodec::Q8_0,
        )?;
        engine.kv_store.free_request(req)?;

        self.docs.push(Document {
            name: name.to_string(),
            tokens,
            snapshot: snap,
        });
        Ok(self.docs.len() - 1)
    }

    /// Lexical token-overlap score in `[0, 1]` (higher is more relevant).
    fn score(query: &[u32], doc: &[u32]) -> f32 {
        if query.is_empty() || doc.is_empty() {
            return 0.0;
        }
        let mut qc: HashMap<u32, usize> = HashMap::new();
        for &t in query {
            *qc.entry(t).or_default() += 1;
        }
        let mut dc: HashMap<u32, usize> = HashMap::new();
        for &t in doc {
            *dc.entry(t).or_default() += 1;
        }
        let overlap: usize = qc
            .iter()
            .map(|(&t, &c)| c.min(dc.get(&t).copied().unwrap_or(0)))
            .sum();
        overlap as f32 / query.len() as f32
    }

    /// Return `(doc_index, score)` for the top-k documents.
    pub fn retrieve(&self, query: &[u32], top_k: usize) -> Vec<(usize, f32)> {
        let mut scored: Vec<(usize, f32)> = self
            .docs
            .iter()
            .enumerate()
            .map(|(i, d)| (i, Self::score(query, &d.tokens)))
            .filter(|(_, s)| *s > 0.0)
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }

    /// Archive a document to disk (portable warm snapshot file).
    pub fn save_document(&self, index: usize, path: &std::path::Path) -> Result<()> {
        let doc = self
            .docs
            .get(index)
            .ok_or_else(|| anyhow!("no document {index}"))?;
        std::fs::write(path, doc.snapshot.to_bytes()?)?;
        Ok(())
    }

    /// Load a previously saved warm snapshot as a new document. Tokens are
    /// optional (used only for lexical retrieval; pass the original text's
    /// tokens for best results).
    pub fn load_document(
        &mut self,
        name: &str,
        path: &std::path::Path,
        tokens: Vec<u32>,
    ) -> Result<usize> {
        let bytes = std::fs::read(path)?;
        let snapshot = WarmSnapshot::from_bytes(&bytes)?;
        self.docs.push(Document {
            name: name.to_string(),
            tokens,
            snapshot,
        });
        Ok(self.docs.len() - 1)
    }

    /// Inject the top-k retrieved documents' KV into `req` starting at
    /// `start_pos`. Returns the number of tokens injected.
    pub fn inject(
        &self,
        engine: &mut InferenceEngine,
        req: u64,
        query: &[u32],
        top_k: usize,
        start_pos: usize,
    ) -> Result<usize> {
        let mut injected = 0usize;
        let mut cursor = start_pos;
        for (i, _) in self.retrieve(query, top_k) {
            let doc = &self.docs[i];
            injected += doc.snapshot.inject(&mut engine.kv_store, req, cursor)?;
            cursor += doc.snapshot.token_count();
        }
        Ok(injected)
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }
    pub fn names(&self) -> Vec<&str> {
        self.docs.iter().map(|d| d.name.as_str()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoring_prefers_overlap() {
        let q = vec![1, 2, 3];
        assert!(RagStore::score(&q, &[1, 2, 3, 4]) > RagStore::score(&q, &[5, 6]));
        assert_eq!(RagStore::score(&q, &[]), 0.0);
        assert_eq!(RagStore::score(&[], &[1]), 0.0);
    }
}
