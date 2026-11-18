//! Virtual-memory manager with device / host / SSD tiering.
//!
//! Every allocation is a numbered *page*. A page normally lives in host RAM
//! ([`VmPage::bytes`]) and may additionally be pinned into a backend device
//! buffer ([`VmPage::gpu`]). The total logical size of resident pages is capped
//! by `budget_bytes`; when the budget is exceeded the least-recently-used page
//! is *spilled* to `ssd_path/page-{id}.bin`. Dirty pages are flushed on spill,
//! and a later [`VirtualMemory::read`] / [`VirtualMemory::write`] transparently
//! reloads them. Pinned pages are evicted by dropping their `DmaBuf` as well.

use crate::backend::ComputeBackend;
use crate::buffer::DmaBuf;
use anyhow::{anyhow, ensure, Result};
use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// One virtual-memory page.
pub struct VmPage {
    /// Host-resident bytes. Empty means the page is spilled to SSD.
    pub bytes: Vec<u8>,
    /// Optional device-resident copy of the same bytes.
    pub gpu: Option<DmaBuf>,
    /// Last access time, used for LRU eviction.
    pub last_used: Instant,
    /// Whether host contents changed since the last SSD flush.
    pub dirty: bool,
}

/// Snapshot of the virtual-memory manager's accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VmStats {
    /// Total number of allocated pages (resident + spilled).
    pub pages: usize,
    /// Pages with a host or device copy in memory.
    pub resident_pages: usize,
    /// Pages whose only copy is on SSD.
    pub spilled_pages: usize,
    /// Pages with a device (`DmaBuf`) copy.
    pub pinned_pages: usize,
    /// Pages with unflushed host modifications.
    pub dirty_pages: usize,
    /// Logical bytes currently resident in memory.
    pub resident_bytes: u64,
    /// Configured residency budget.
    pub budget_bytes: u64,
    /// Number of SSD<->host transfers performed so far.
    pub swaps: u64,
}

/// A tiered virtual-memory manager parametrised over a compute backend.
pub struct VirtualMemory<T: ComputeBackend> {
    backend: Arc<T>,
    pages: HashMap<u64, VmPage>,
    next_page: u64,
    budget_bytes: u64,
    ssd_path: PathBuf,
    swaps: u64,
}

impl<T: ComputeBackend> VirtualMemory<T> {
    /// Create a manager. The SSD directory is created on a best-effort basis;
    /// [`Self::spill`] re-attempts creation before writing a page file.
    pub fn new(backend: Arc<T>, budget_bytes: u64, ssd_path: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&ssd_path);
        Self {
            backend,
            pages: HashMap::new(),
            next_page: 0,
            budget_bytes,
            ssd_path,
            swaps: 0,
        }
    }

    /// Path of the SSD backing file for a page.
    fn page_file(&self, id: u64) -> PathBuf {
        self.ssd_path.join(format!("page-{}.bin", id))
    }

    /// Logical bytes a page occupies in memory (counted once, even if pinned).
    fn page_resident_bytes(page: &VmPage) -> u64 {
        if !page.bytes.is_empty() {
            page.bytes.len() as u64
        } else if let Some(gpu) = &page.gpu {
            gpu.len() as u64
        } else {
            0
        }
    }

    fn resident_bytes(&self) -> u64 {
        self.pages.values().map(Self::page_resident_bytes).sum()
    }

    /// Allocate a new zero-filled page and return its id.
    pub fn allocate(&mut self, bytes: usize) -> Result<u64> {
        ensure!(bytes > 0, "cannot allocate a zero-length VM page");
        let id = self.next_page;
        self.next_page = self
            .next_page
            .checked_add(1)
            .ok_or_else(|| anyhow!("VM page id overflow"))?;
        self.pages.insert(
            id,
            VmPage {
                bytes: vec![0u8; bytes],
                gpu: None,
                last_used: Instant::now(),
                dirty: false,
            },
        );
        self.enforce_budget()?;
        Ok(id)
    }

    /// Make sure a page has host-resident bytes, reloading from SSD if needed.
    fn ensure_resident(&mut self, id: u64) -> Result<()> {
        let needs_load = match self.pages.get(&id) {
            Some(page) => page.bytes.is_empty(),
            None => return Err(anyhow!("VM page {} not found", id)),
        };
        if !needs_load {
            return Ok(());
        }

        let path = self.page_file(id);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Err(anyhow!(
                    "spilled VM page {} is missing its backing file {}",
                    id,
                    path.display()
                ));
            }
            Err(e) => {
                return Err(anyhow!(
                    "failed to read VM page {} from {}: {}",
                    id,
                    path.display(),
                    e
                ));
            }
        };
        {
            let page = self
                .pages
                .get_mut(&id)
                .ok_or_else(|| anyhow!("VM page {} not found", id))?;
            page.bytes = bytes;
            page.last_used = Instant::now();
        }
        self.swaps += 1; // SSD -> host
        Ok(())
    }

    /// Read a page's bytes (transparently reloading from SSD when spilled).
    pub fn read(&mut self, page: u64) -> Result<Vec<u8>> {
        self.ensure_resident(page)?;
        let bytes = {
            let entry = self
                .pages
                .get_mut(&page)
                .ok_or_else(|| anyhow!("VM page {} not found", page))?;
            entry.last_used = Instant::now();
            entry.bytes.clone()
        };
        // Re-clamp the budget in case the reload pushed us over it. The clone
        // above was taken first, so the returned data is always valid.
        self.enforce_budget()?;
        Ok(bytes)
    }

    /// Overwrite a page's bytes. A pinned device copy is kept coherent.
    pub fn write(&mut self, page: u64, data: &[u8]) -> Result<()> {
        self.ensure_resident(page)?;
        let previous_gpu = {
            let entry = self
                .pages
                .get_mut(&page)
                .ok_or_else(|| anyhow!("VM page {} not found", page))?;
            entry.bytes = data.to_vec();
            entry.dirty = true;
            entry.last_used = Instant::now();
            entry.gpu.take()
        };
        if let Some(buf) = previous_gpu {
            let updated = if buf.len() >= data.len() {
                self.backend.copy_h2d(data, &buf)?;
                buf
            } else {
                let new_buf = self.backend.alloc(data.len())?;
                self.backend.copy_h2d(data, &new_buf)?;
                new_buf
            };
            self.pages
                .get_mut(&page)
                .ok_or_else(|| anyhow!("VM page {} not found", page))?
                .gpu = Some(updated);
        }
        self.enforce_budget()?;
        Ok(())
    }

    /// Copy a page into a fresh device buffer, replacing any previous copy.
    pub fn pin_to_device(&mut self, page: u64) -> Result<()> {
        self.ensure_resident(page)?;
        let bytes = {
            let entry = self
                .pages
                .get(&page)
                .ok_or_else(|| anyhow!("VM page {} not found", page))?;
            entry.bytes.clone()
        };
        let buf = self.backend.alloc(bytes.len())?;
        self.backend.copy_h2d(&bytes, &buf)?;
        {
            let entry = self
                .pages
                .get_mut(&page)
                .ok_or_else(|| anyhow!("VM page {} not found", page))?;
            entry.gpu = Some(buf); // drops any previous device copy
            entry.last_used = Instant::now();
        }
        self.enforce_budget()?;
        Ok(())
    }

    /// Spill one page to SSD, flushing dirty data and dropping its device copy.
    /// Returns the number of logical bytes freed from memory.
    fn spill(&mut self, id: u64) -> Result<usize> {
        let path = self.page_file(id);
        // Take the page out of the map for the duration of the operation: no
        // borrow of `self.pages` then overlaps backend / filesystem access.
        let mut page = match self.pages.remove(&id) {
            Some(page) => page,
            None => return Err(anyhow!("VM page {} not found", id)),
        };
        let freed = Self::page_resident_bytes(&page) as usize;
        if freed == 0 {
            self.pages.insert(id, page);
            return Ok(0);
        }

        // Flush the page contents: prefer the host mirror, otherwise copy back
        // from the device buffer before discarding it.
        let contents = if !page.bytes.is_empty() {
            page.bytes.clone()
        } else if let Some(gpu) = &page.gpu {
            let mut buf = vec![0u8; gpu.len()];
            if let Err(e) = self.backend.copy_d2h(gpu, &mut buf) {
                self.pages.insert(id, page);
                return Err(e);
            }
            buf
        } else {
            Vec::new()
        };

        if !contents.is_empty() || page.dirty {
            let flushed = std::fs::create_dir_all(&self.ssd_path)
                .and_then(|_| std::fs::write(&path, &contents));
            if let Err(e) = flushed {
                self.pages.insert(id, page); // keep the page resident on failure
                return Err(anyhow!(
                    "failed to flush VM page {} to {}: {}",
                    id,
                    path.display(),
                    e
                ));
            }
        }

        // Release both memory tiers and hand the page back as spilled.
        page.bytes.clear();
        page.bytes.shrink_to_fit();
        page.gpu = None; // DmaBuf drop is harmless for host-owned CPU buffers
        page.dirty = false;
        page.last_used = Instant::now();
        self.pages.insert(id, page);
        self.swaps += 1; // host/device -> SSD
        Ok(freed)
    }

    /// Evict the least-recently-used resident page. Returns bytes freed (0 if
    /// every page is already spilled).
    pub fn evict_lru(&mut self) -> Result<usize> {
        let victim = self
            .pages
            .iter()
            .filter(|(_, page)| Self::page_resident_bytes(page) > 0)
            .min_by_key(|(_, page)| page.last_used)
            .map(|(id, _)| *id);
        match victim {
            Some(id) => self.spill(id),
            None => Ok(0),
        }
    }

    /// Spill LRU pages until the resident footprint fits the budget.
    fn enforce_budget(&mut self) -> Result<()> {
        while self.resident_bytes() > self.budget_bytes {
            let victim = self
                .pages
                .iter()
                .filter(|(_, page)| Self::page_resident_bytes(page) > 0)
                .min_by_key(|(_, page)| page.last_used)
                .map(|(id, _)| *id);
            match victim {
                Some(id) => {
                    self.spill(id)?;
                }
                None => break,
            }
        }
        Ok(())
    }

    /// Current accounting snapshot.
    pub fn stats(&self) -> VmStats {
        let mut stats = VmStats {
            pages: self.pages.len(),
            budget_bytes: self.budget_bytes,
            swaps: self.swaps,
            ..VmStats::default()
        };
        for page in self.pages.values() {
            let resident = Self::page_resident_bytes(page) > 0;
            if resident {
                stats.resident_pages += 1;
                stats.resident_bytes += Self::page_resident_bytes(page);
            } else {
                stats.spilled_pages += 1;
            }
            if page.gpu.is_some() {
                stats.pinned_pages += 1;
            }
            if page.dirty {
                stats.dirty_pages += 1;
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_backend::CpuBackend;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "novium_vm_test_{}_{}_{}",
                std::process::id(),
                id,
                Instant::now().elapsed().as_nanos()
            ));
            let _ = std::fs::create_dir_all(&path);
            Self(path)
        }
        fn path(&self) -> &PathBuf {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn manager(budget: u64) -> (TempDir, VirtualMemory<CpuBackend>) {
        let dir = TempDir::new();
        let backend = Arc::new(CpuBackend::new());
        let vm = VirtualMemory::new(backend, budget, dir.path().clone());
        (dir, vm)
    }

    #[test]
    fn allocate_write_read_roundtrip() {
        let (_dir, mut vm) = manager(4096);
        let id = vm.allocate(1024).unwrap();
        let payload: Vec<u8> = (0..1024).map(|i| (i * 3 + 1) as u8).collect();
        vm.write(id, &payload).unwrap();
        assert_eq!(vm.read(id).unwrap(), payload);

        let stats = vm.stats();
        assert_eq!(stats.pages, 1);
        assert_eq!(stats.resident_pages, 1);
        assert_eq!(stats.resident_bytes, 1024);
        assert_eq!(stats.dirty_pages, 1);
        assert_eq!(stats.pinned_pages, 0);
    }

    #[test]
    fn budget_forces_spill_and_dirty_flush() {
        let (dir, mut vm) = manager(100);
        let p1 = vm.allocate(64).unwrap();
        let payload: Vec<u8> = vec![0xAB; 64];
        vm.write(p1, &payload).unwrap();

        // Adding a second page must evict the older (LRU) page.
        let p2 = vm.allocate(64).unwrap();
        let stats = vm.stats();
        assert_eq!(stats.pages, 2);
        assert!(stats.resident_bytes <= 100, "budget exceeded: {:?}", stats);
        assert_eq!(stats.spilled_pages, 1);
        assert!(stats.swaps >= 1);

        // Dirty contents were flushed to page-{id}.bin.
        assert!(dir.path().join(format!("page-{}.bin", p1)).exists());

        // Reading the spilled page transparently reloads it with the flushed bytes.
        assert_eq!(vm.read(p1).unwrap(), payload);
        // The other page is still readable (zero-filled).
        assert_eq!(vm.read(p2).unwrap(), vec![0u8; 64]);
    }

    #[test]
    fn pin_to_device_and_evict_pinned_page() {
        let (_dir, mut vm) = manager(4096);
        let id = vm.allocate(256).unwrap();
        let payload: Vec<u8> = (0..256).map(|i| (255 - i) as u8).collect();
        vm.write(id, &payload).unwrap();
        vm.pin_to_device(id).unwrap();
        assert_eq!(vm.stats().pinned_pages, 1);

        // Evicting a pinned page writes back and drops its DmaBuf.
        let freed = vm.evict_lru().unwrap();
        assert_eq!(freed, 256);
        let stats = vm.stats();
        assert_eq!(stats.pinned_pages, 0);
        assert_eq!(stats.spilled_pages, 1);
        assert_eq!(stats.dirty_pages, 0);

        // Data survives the round trip.
        assert_eq!(vm.read(id).unwrap(), payload);
    }

    #[test]
    fn missing_pages_and_zero_length_are_errors() {
        let (_dir, mut vm) = manager(4096);
        assert!(vm.read(999).is_err());
        assert!(vm.write(999, &[1, 2, 3]).is_err());
        assert!(vm.pin_to_device(999).is_err());
        assert!(vm.allocate(0).is_err());
        assert_eq!(vm.evict_lru().unwrap(), 0);
        let stats = vm.stats();
        assert_eq!(stats.pages, 0);
        assert_eq!(stats.budget_bytes, 4096);
        assert_eq!(stats.swaps, 0);
    }
}
