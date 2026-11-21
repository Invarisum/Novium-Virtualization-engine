//! AirLLM-style tiered weight residency: tensors live on SSD, are fetched on
//! demand, and are cached in system RAM under a hard budget with LRU eviction.

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::model::gguf::{GgufReader, GgufTensorInfo, GgufTensorType};

#[derive(Debug, Clone, Copy)]
pub struct TierStats {
    pub ram_bytes: u64,
    pub ssd_reads: u64,
    pub ram_hits: u64,
    pub prefetches: u64,
    pub evictions: u64,
}

struct CacheEntry {
    data: Arc<Vec<u8>>,
    last_used: Instant,
    size: u64,
}

struct State {
    cache: HashMap<String, CacheEntry>,
    ram_bytes: u64,
    ram_budget: u64,
    ssd_reads: u64,
    ram_hits: u64,
    prefetches: u64,
    evictions: u64,
}

struct Core {
    infos: HashMap<String, GgufTensorInfo>,
    data_offset: u64,
    read_file: Mutex<File>,
    layer_names: Vec<Vec<String>>,
    state: Mutex<State>,
}

impl Core {
    fn read_from_ssd(&self, info: &GgufTensorInfo) -> Result<Vec<u8>> {
        let size = info.byte_size() as usize;
        let mut buf = vec![0u8; size];
        let mut file = self.read_file.lock().unwrap();
        file.seek(SeekFrom::Start(self.data_offset + info.offset))?;
        file.read_exact(&mut buf)
            .with_context(|| format!("failed to read tensor {}", info.name))?;
        Ok(buf)
    }

    fn evict_locked(state: &mut State, needed: u64) {
        if state.ram_budget == 0 {
            return;
        }
        while state.ram_bytes.saturating_add(needed) > state.ram_budget && !state.cache.is_empty() {
            let victim = state
                .cache
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(name, _)| name.clone());
            if let Some(name) = victim {
                if let Some(entry) = state.cache.remove(&name) {
                    state.ram_bytes = state.ram_bytes.saturating_sub(entry.size);
                    state.evictions += 1;
                }
            }
        }
    }

    fn tensor(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        let info = self
            .infos
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("unknown tensor: {}", name))?;

        {
            let mut state = self.state.lock().unwrap();
            let hit = state.cache.get_mut(name).map(|entry| {
                entry.last_used = Instant::now();
                Arc::clone(&entry.data)
            });
            if let Some(data) = hit {
                state.ram_hits += 1;
                return Ok(data);
            }
        }

        let data = Arc::new(self.read_from_ssd(&info)?);
        let size = info.byte_size();

        let mut state = self.state.lock().unwrap();
        state.ssd_reads += 1;
        let hit = state.cache.get_mut(name).map(|entry| {
            entry.last_used = Instant::now();
            Arc::clone(&entry.data)
        });
        if let Some(data) = hit {
            state.ram_hits += 1;
            return Ok(data);
        }
        Self::evict_locked(&mut state, size);
        state.ram_bytes = state.ram_bytes.saturating_add(size);
        state.cache.insert(
            name.to_string(),
            CacheEntry {
                data: Arc::clone(&data),
                last_used: Instant::now(),
                size,
            },
        );
        Ok(data)
    }

    fn layer_tensor_names(&self, layer: usize) -> Vec<String> {
        self.layer_names.get(layer).cloned().unwrap_or_default()
    }
}

pub struct TieredWeightStore {
    core: Arc<Core>,
    prefetch_tx: Option<SyncSender<Vec<String>>>,
    worker: Option<JoinHandle<()>>,
}

impl TieredWeightStore {
    pub fn open(gguf_path: &str, ram_budget_bytes: u64, prefetch_depth: usize) -> Result<Self> {
        let reader = GgufReader::open(gguf_path)?;
        let data_offset = reader.data_offset();
        let infos: HashMap<String, GgufTensorInfo> = reader
            .tensors()
            .iter()
            .map(|t| (t.name.clone(), t.clone()))
            .collect();

        let mut layer_names: Vec<Vec<String>> = Vec::new();
        for info in reader.tensors() {
            if info.name == "token_embd.weight" {
                while layer_names.len() < 1 {
                    layer_names.push(Vec::new());
                }
                layer_names[0].push(info.name.clone());
                continue;
            }
            if let Some(layer) = layer_index(&info.name) {
                while layer_names.len() <= layer {
                    layer_names.push(Vec::new());
                }
                layer_names[layer].push(info.name.clone());
            }
        }

        let read_file = File::open(gguf_path)
            .with_context(|| format!("failed to open {} for tensor reads", gguf_path))?;
        let core = Arc::new(Core {
            infos,
            data_offset,
            read_file: Mutex::new(read_file),
            layer_names,
            state: Mutex::new(State {
                cache: HashMap::new(),
                ram_bytes: 0,
                ram_budget: ram_budget_bytes,
                ssd_reads: 0,
                ram_hits: 0,
                prefetches: 0,
                evictions: 0,
            }),
        });

        let (prefetch_tx, worker) = if prefetch_depth > 0 {
            let (tx, rx) = mpsc::sync_channel::<Vec<String>>(prefetch_depth);
            let worker_core = Arc::clone(&core);
            let handle = std::thread::spawn(move || {
                while let Ok(names) = rx.recv() {
                    for name in names {
                        let _ = worker_core.tensor(&name);
                    }
                }
            });
            (Some(tx), Some(handle))
        } else {
            (None, None)
        };

        Ok(Self {
            core,
            prefetch_tx,
            worker,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<Arc<Vec<u8>>> {
        self.core.tensor(name)
    }

    pub fn tensor_info(&self, name: &str) -> Option<(GgufTensorType, Vec<u64>, u64)> {
        self.core
            .infos
            .get(name)
            .map(|info| (info.tensor_type, info.dimensions.clone(), info.byte_size()))
    }

    pub fn layer_tensor_names(&self, layer: usize) -> Vec<String> {
        self.core.layer_tensor_names(layer)
    }

    pub fn prefetch_layer(&self, layer: usize) {
        let tx = match &self.prefetch_tx {
            Some(tx) => tx,
            None => return,
        };
        self.core.state.lock().unwrap().prefetches += 1;
        let _ = tx.try_send(self.core.layer_tensor_names(layer));
    }

    pub fn evict_to_budget(&self) {
        let mut state = self.core.state.lock().unwrap();
        Core::evict_locked(&mut state, 0);
    }

    pub fn stats(&self) -> TierStats {
        let state = self.core.state.lock().unwrap();
        TierStats {
            ram_bytes: state.ram_bytes,
            ssd_reads: state.ssd_reads,
            ram_hits: state.ram_hits,
            prefetches: state.prefetches,
            evictions: state.evictions,
        }
    }

    pub fn clear_cache(&self) {
        let mut state = self.core.state.lock().unwrap();
        state.cache.clear();
        state.ram_bytes = 0;
    }
}

impl Drop for TieredWeightStore {
    fn drop(&mut self) {
        drop(self.prefetch_tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn layer_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let end = rest.find('.')?;
    rest[..end].parse::<usize>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    fn put_str(buf: &mut Vec<u8>, value: &str) {
        buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
        buf.extend_from_slice(value.as_bytes());
    }

    fn write_tiny_gguf(path: &std::path::Path) {
        let tensors: Vec<(&str, Vec<u64>)> = vec![
            ("token_embd.weight", vec![4, 4]),
            ("blk.0.attn_q.weight", vec![4, 4]),
            ("blk.0.attn_k.weight", vec![4, 4]),
            ("blk.1.attn_q.weight", vec![4, 4]),
        ];
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let mut data = Vec::new();
        let mut offsets = Vec::new();
        for (_, dims) in &tensors {
            let len: u64 = dims.iter().product();
            offsets.push(data.len() as u64);
            for i in 0..len {
                data.extend_from_slice(&(i as f32).to_le_bytes());
            }
        }
        for (i, (name, dims)) in tensors.iter().enumerate() {
            put_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&offsets[i].to_le_bytes());
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&data);
        std::fs::write(path, buf).unwrap();
    }

    fn temp_gguf(tag: &str) -> std::path::PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "nve-tiered-{}-{}-{}.gguf",
            std::process::id(),
            tag,
            n
        ))
    }

    #[test]
    fn tiered_cache_ram_hits_budget_eviction_and_clear() {
        let path = temp_gguf("cache");
        write_tiny_gguf(&path);
        let path = path.to_str().unwrap();

        let store = TieredWeightStore::open(path, 128, 0).unwrap();

        let (ty, dims, size) = store.tensor_info("blk.0.attn_q.weight").unwrap();
        assert_eq!(ty, GgufTensorType::F32);
        assert_eq!(dims, vec![4, 4]);
        assert_eq!(size, 64);
        assert!(store.tensor_info("missing").is_none());

        assert_eq!(
            store.layer_tensor_names(0),
            vec![
                "token_embd.weight".to_string(),
                "blk.0.attn_q.weight".to_string(),
                "blk.0.attn_k.weight".to_string(),
            ]
        );
        assert_eq!(
            store.layer_tensor_names(1),
            vec!["blk.1.attn_q.weight".to_string()]
        );

        let first = store.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(first.len(), 64);
        let s = store.stats();
        assert_eq!(s.ssd_reads, 1);
        assert_eq!(s.ram_hits, 0);
        assert_eq!(s.ram_bytes, 64);

        let second = store.tensor("blk.0.attn_q.weight").unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        let s = store.stats();
        assert_eq!(s.ram_hits, 1);
        assert_eq!(s.ssd_reads, 1);

        store.tensor("blk.0.attn_k.weight").unwrap();
        store.tensor("token_embd.weight").unwrap();
        let s = store.stats();
        assert_eq!(s.evictions, 1);
        assert_eq!(s.ssd_reads, 3);
        assert_eq!(s.ram_bytes, 128);

        store.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(store.stats().ssd_reads, 4);

        store.clear_cache();
        let s = store.stats();
        assert_eq!(s.ram_bytes, 0);
        store.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(store.stats().ssd_reads, 5);

        drop(store);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiered_prefetch_worker() {
        let path = temp_gguf("prefetch");
        write_tiny_gguf(&path);
        let path = path.to_str().unwrap();

        let store = TieredWeightStore::open(path, 0, 2).unwrap();
        store.prefetch_layer(0);
        assert_eq!(store.stats().prefetches, 1);

        let deadline = Instant::now() + Duration::from_secs(2);
        while store.stats().ssd_reads < 3 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            store.stats().ssd_reads >= 3,
            "worker should fetch layer tensors"
        );

        drop(store);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn tiered_evict_to_budget_noop_when_unbounded() {
        let path = temp_gguf("evict");
        write_tiny_gguf(&path);
        let path = path.to_str().unwrap();

        let store = TieredWeightStore::open(path, 0, 0).unwrap();
        store.tensor("blk.0.attn_q.weight").unwrap();
        store.evict_to_budget();
        assert_eq!(store.stats().ram_bytes, 64);
        assert_eq!(store.stats().evictions, 0);

        drop(store);
        let _ = std::fs::remove_file(path);
    }
}
