//! GPU-resident KV cache pool with paged allocation and host/device transfer.
//!
//! [`GpuKvPool`] hands out fixed-size [`GpuBlockId`] pages backed by
//! [`DmaBuf`] device allocations. Pages are materialised lazily through
//! [`ComputeBackend::alloc`] and released back to the driver on
//! [`GpuKvPool::free`], so `allocated_bytes()` always reports device memory
//! that is currently in use by the pool — useful when making memory-tiering
//! decisions.

use crate::backend::ComputeBackend;
use crate::buffer::DmaBuf;
use anyhow::{bail, Context, Result};
use std::sync::Arc;

/// Opaque handle to one page (block) of GPU KV storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuBlockId(pub u32);

/// Fixed-capacity pool of GPU-resident KV blocks.
///
/// The free list gives LIFO reuse of slot indices. A slot's [`DmaBuf`] is
/// created on first allocation and dropped on `free`, which releases the
/// device allocation via the backend's runtime.
pub struct GpuKvPool<T: ComputeBackend> {
    backend: Arc<T>,
    block_bytes: usize,
    blocks: Vec<Option<DmaBuf>>,
    free: Vec<GpuBlockId>,
    /// Whether host staging buffers used during transfers should be pinned
    /// (page-locked). This is a hint for callers/backends that support it;
    /// the pool itself only performs ordinary host allocations.
    pub pinned_host: bool,
    allocated_bytes: u64,
}

impl<T: ComputeBackend> GpuKvPool<T> {
    /// Create a pool of `capacity` pages of `block_bytes` bytes each.
    ///
    /// No device memory is allocated until [`GpuKvPool::alloc`] is called.
    pub fn new(backend: Arc<T>, block_bytes: usize, capacity: usize) -> Self {
        // GpuBlockId is a u32, so never hand out ids that cannot be represented.
        let capacity = capacity.min(u32::MAX as usize);
        let free = (0..capacity).map(|i| GpuBlockId(i as u32)).collect();
        Self {
            backend,
            block_bytes,
            blocks: (0..capacity).map(|_| None).collect(),
            free,
            pinned_host: false,
            allocated_bytes: 0,
        }
    }

    /// Allocate a page, returning its id. Fails if the pool is exhausted or
    /// the backend cannot allocate device memory.
    pub fn alloc(&mut self) -> Result<GpuBlockId> {
        let id = self
            .free
            .pop()
            .context("GPU KV pool exhausted: no free blocks")?;
        let idx = id.0 as usize;

        // A slot may already hold a DmaBuf only if it was never released;
        // in that case reuse it without another backend allocation.
        if self.blocks[idx].is_none() {
            let buf = match self.backend.alloc(self.block_bytes) {
                Ok(buf) => buf,
                Err(e) => {
                    self.free.push(id);
                    return Err(e).context("failed to allocate GPU KV block");
                }
            };
            if buf.len() < self.block_bytes {
                self.free.push(id);
                bail!(
                    "backend returned an undersized device buffer ({} < {} bytes)",
                    buf.len(),
                    self.block_bytes
                );
            }
            self.blocks[idx] = Some(buf);
        }
        self.allocated_bytes = self.allocated_bytes.saturating_add(self.block_bytes as u64);
        Ok(id)
    }

    /// Release a page back to the pool, dropping its device allocation.
    pub fn free(&mut self, id: GpuBlockId) -> Result<()> {
        if !self.is_allocated(id) {
            bail!(
                "cannot free GPU block {:?}: not allocated or out of range",
                id
            );
        }
        let idx = id.0 as usize;
        // Dropping the DmaBuf frees the device allocation through the runtime.
        self.blocks[idx] = None;
        self.allocated_bytes = self.allocated_bytes.saturating_sub(self.block_bytes as u64);
        self.free.push(id);
        Ok(())
    }

    /// Copy host bytes into the beginning of a page.
    pub fn upload(&self, id: GpuBlockId, data: &[u8]) -> Result<()> {
        let buf = self.block(id)?;
        if data.len() > self.block_bytes {
            bail!(
                "upload of {} bytes exceeds block size of {} bytes",
                data.len(),
                self.block_bytes
            );
        }
        self.backend
            .copy_h2d(data, buf)
            .context("H2D copy into GPU KV block failed")
    }

    /// Copy the beginning of a page into host memory.
    pub fn download(&self, id: GpuBlockId, out: &mut [u8]) -> Result<()> {
        let buf = self.block(id)?;
        if out.len() > self.block_bytes {
            bail!(
                "download of {} bytes exceeds block size of {} bytes",
                out.len(),
                self.block_bytes
            );
        }
        self.backend
            .copy_d2h(buf, out)
            .context("D2H copy from GPU KV block failed")
    }

    /// Bytes of device memory currently held by allocated pages in this pool.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Number of pages this pool can hold.
    pub fn capacity(&self) -> usize {
        self.blocks.len()
    }

    /// Whether `id` is a valid, currently allocated page of this pool.
    pub fn is_allocated(&self, id: GpuBlockId) -> bool {
        let idx = id.0 as usize;
        idx < self.blocks.len() && self.blocks[idx].is_some()
    }

    /// Copy one page from `self` into `dst` via a host staging buffer
    /// (device-to-host, then host-to-device).
    ///
    /// Both blocks must be allocated and the two pools must use the same
    /// block size. This is the building block for tiering KV pages between
    /// GPU pools (or to a host-resident pool).
    pub fn transfer_between(
        &self,
        dst: &GpuKvPool<T>,
        src_id: GpuBlockId,
        dst_id: GpuBlockId,
    ) -> Result<()> {
        if self.block_bytes != dst.block_bytes {
            bail!(
                "cannot transfer between pools with different block sizes ({} vs {} bytes)",
                self.block_bytes,
                dst.block_bytes
            );
        }
        let src = self.block(src_id)?;
        let dst_buf = dst.block(dst_id)?;

        let mut staging = vec![0u8; self.block_bytes];
        self.backend
            .copy_d2h(src, &mut staging)
            .context("D2H staging copy failed during KV block transfer")?;
        dst.backend
            .copy_h2d(&staging, dst_buf)
            .context("H2D staging copy failed during KV block transfer")?;
        Ok(())
    }

    /// Resolve an id to its device buffer with bounds/allocation checks.
    fn block(&self, id: GpuBlockId) -> Result<&DmaBuf> {
        let idx = id.0 as usize;
        let slot = self
            .blocks
            .get(idx)
            .with_context(|| format!("GPU block {:?} is out of range", id))?;
        slot.as_ref()
            .with_context(|| format!("GPU block {:?} is not allocated", id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendType;
    use anyhow::{bail, Context};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Minimal in-memory ComputeBackend: device buffers are plain host `Vec`s
    /// kept in a map keyed by the pointer handed to `DmaBuf`.
    struct MockBackend {
        mem: Mutex<HashMap<usize, Vec<u8>>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                mem: Mutex::new(HashMap::new()),
            }
        }
    }

    impl ComputeBackend for MockBackend {
        fn backend_type(&self) -> BackendType {
            BackendType::Cpu
        }
        fn device_name(&self) -> &str {
            "mock-device"
        }
        fn alloc(&self, bytes: usize) -> Result<DmaBuf> {
            let mut data = vec![0u8; bytes];
            let ptr = data.as_mut_ptr();
            self.mem.lock().unwrap().insert(ptr as usize, data);
            Ok(DmaBuf::new(ptr, bytes, 0))
        }
        fn copy_h2d(&self, host: &[u8], device: &DmaBuf) -> Result<()> {
            let mut mem = self.mem.lock().unwrap();
            let slot = mem
                .get_mut(&(device.as_ptr() as usize))
                .context("unknown mock device buffer")?;
            if host.len() > slot.len() {
                bail!("mock H2D: host buffer larger than device buffer");
            }
            slot[..host.len()].copy_from_slice(host);
            Ok(())
        }
        fn copy_d2h(&self, device: &DmaBuf, host: &mut [u8]) -> Result<()> {
            let mem = self.mem.lock().unwrap();
            let slot = mem
                .get(&(device.as_ptr() as usize))
                .context("unknown mock device buffer")?;
            if host.len() > slot.len() {
                bail!("mock D2H: host buffer larger than device buffer");
            }
            host.copy_from_slice(&slot[..host.len()]);
            Ok(())
        }
        fn gemm_f32(
            &self,
            _m: usize,
            _n: usize,
            _k: usize,
            _a: &DmaBuf,
            _b: &DmaBuf,
            _c: &DmaBuf,
        ) -> Result<()> {
            bail!("not implemented in mock backend")
        }
        fn rms_norm_f32(
            &self,
            _input: &DmaBuf,
            _weight: &DmaBuf,
            _output: &DmaBuf,
            _len: usize,
            _eps: f32,
        ) -> Result<()> {
            bail!("not implemented in mock backend")
        }
        fn rope_f32(
            &self,
            _input: &DmaBuf,
            _pos: usize,
            _head_dim: usize,
            _theta: f32,
        ) -> Result<()> {
            bail!("not implemented in mock backend")
        }
        fn silu_mul_f32(
            &self,
            _gate: &DmaBuf,
            _up: &DmaBuf,
            _output: &DmaBuf,
            _len: usize,
        ) -> Result<()> {
            bail!("not implemented in mock backend")
        }
        fn synchronize(&self) -> Result<()> {
            Ok(())
        }
    }

    fn pool(capacity: usize) -> GpuKvPool<MockBackend> {
        GpuKvPool::new(Arc::new(MockBackend::new()), 16, capacity)
    }

    #[test]
    fn new_pool_starts_empty() {
        let p = pool(4);
        assert_eq!(p.capacity(), 4);
        assert_eq!(p.allocated_bytes(), 0);
        assert!(!p.is_allocated(GpuBlockId(0)));
        assert!(!p.is_allocated(GpuBlockId(3)));
        assert!(!p.pinned_host);
    }

    #[test]
    fn alloc_free_and_accounting() {
        let mut p = pool(2);
        let a = p.alloc().unwrap();
        let b = p.alloc().unwrap();
        assert_ne!(a, b);
        assert!(p.is_allocated(a));
        assert!(p.is_allocated(b));
        assert_eq!(p.allocated_bytes(), 32);

        // Exhausted pool returns an error rather than panicking.
        assert!(p.alloc().is_err());

        p.free(a).unwrap();
        assert!(!p.is_allocated(a));
        assert_eq!(p.allocated_bytes(), 16);

        // Slot is reused (LIFO free list).
        let a2 = p.alloc().unwrap();
        assert_eq!(a2, a);
        assert_eq!(p.allocated_bytes(), 32);
    }

    #[test]
    fn invalid_ids_never_panic() {
        let mut p = pool(1);
        let id = GpuBlockId(99);
        assert!(!p.is_allocated(id));
        assert!(p.free(id).is_err());
        assert!(p.upload(id, &[1, 2, 3]).is_err());
        let mut out = [0u8; 3];
        assert!(p.download(id, &mut out).is_err());

        let live = p.alloc().unwrap();
        assert!(p.free(live).is_ok());
        // Double free is rejected.
        assert!(p.free(live).is_err());
        // Upload/download on a freed block is rejected.
        assert!(p.upload(live, &[1]).is_err());
        assert!(p.download(live, &mut out).is_err());
    }

    #[test]
    fn oversized_transfers_are_rejected() {
        let mut p = pool(1);
        let id = p.alloc().unwrap();
        assert!(p.upload(id, &[0u8; 17]).is_err());
        let mut out = [0u8; 17];
        assert!(p.download(id, &mut out).is_err());
        // A partial page is accepted.
        assert!(p.upload(id, &[7, 8, 9]).is_ok());
        let mut small = [0u8; 3];
        p.download(id, &mut small).unwrap();
        assert_eq!(small, [7, 8, 9]);
    }

    #[test]
    fn upload_download_roundtrip() {
        let mut p = pool(2);
        let id = p.alloc().unwrap();
        let data: Vec<u8> = (0..16).collect();
        p.upload(id, &data).unwrap();
        let mut out = vec![0u8; 16];
        p.download(id, &mut out).unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn transfer_between_pools() {
        let backend = Arc::new(MockBackend::new());
        let mut src = GpuKvPool::new(backend.clone(), 16, 2);
        let mut dst = GpuKvPool::new(backend, 16, 2);

        let src_id = src.alloc().unwrap();
        let dst_id = dst.alloc().unwrap();

        let data: Vec<u8> = (0..16).map(|i| i * 3).collect();
        src.upload(src_id, &data).unwrap();

        src.transfer_between(&dst, src_id, dst_id).unwrap();

        let mut out = vec![0u8; 16];
        dst.download(dst_id, &mut out).unwrap();
        assert_eq!(out, data);

        // Invalid ids are rejected without panicking.
        assert!(src.transfer_between(&dst, GpuBlockId(99), dst_id).is_err());
        assert!(src.transfer_between(&dst, src_id, GpuBlockId(99)).is_err());
    }

    #[test]
    fn transfer_rejects_mismatched_block_sizes() {
        let mut src = pool(1); // 16-byte blocks
        let mut small = GpuKvPool::new(Arc::new(MockBackend::new()), 8, 1);
        let src_id = src.alloc().unwrap();
        let small_id = small.alloc().unwrap();
        assert!(src.transfer_between(&small, src_id, small_id).is_err());
    }
}
