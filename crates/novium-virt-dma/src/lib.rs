//! DMA engine: safe Rust wrapper over the C++ descriptor ring FFI.
//! Provides async transfer submission, bandwidth-governed polling, and
//! integration with the KV-cache migration path.

use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum NveError {
    Success = 0,
    InvalidArg = -1,
    Backpressure = -2,
    NotFound = -3,
}

impl std::fmt::Display for NveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NveError({:?})", self)
    }
}

impl std::error::Error for NveError {}

#[allow(non_camel_case_types)]
mod ffi {
    use super::*;
    extern "C" {
        pub fn nve_dma_ring_create(depth: usize, max_bytes: usize) -> *mut c_void;
        pub fn nve_dma_ring_destroy(ring: *mut c_void);
        pub fn nve_dma_submit(
            ring: *mut c_void,
            src: *const c_void,
            dst: *mut c_void,
            n: usize,
            prio: i32,
        ) -> i64;
        pub fn nve_dma_poll(ring: *mut c_void, out: *mut i64, cap: i32) -> i32;
        pub fn nve_dma_set_bandwidth_cap(ring: *mut c_void, mb_per_s: f64);
    }
}

pub struct DmaRing {
    ptr: *mut c_void,
}

unsafe impl Send for DmaRing {}
unsafe impl Sync for DmaRing {}

impl DmaRing {
    pub fn new(depth: usize, max_bytes: usize) -> Result<Self, NveError> {
        unsafe {
            let ptr = ffi::nve_dma_ring_create(depth, max_bytes);
            if ptr.is_null() {
                return Err(NveError::InvalidArg);
            }
            Ok(Self { ptr })
        }
    }

    pub fn submit(&self, src: &[u8], dst: &mut [u8], prio: i32) -> Result<i64, NveError> {
        unsafe {
            let ticket = ffi::nve_dma_submit(
                self.ptr,
                src.as_ptr() as *const c_void,
                dst.as_mut_ptr() as *mut c_void,
                src.len().min(dst.len()),
                prio,
            );
            if ticket < 0 {
                return Err(NveError::Backpressure);
            }
            Ok(ticket)
        }
    }

    pub fn poll(&self, max: usize) -> Vec<i64> {
        unsafe {
            let mut buf = vec![0i64; max];
            let count = ffi::nve_dma_poll(self.ptr, buf.as_mut_ptr(), max as i32);
            buf.truncate(count as usize);
            buf
        }
    }

    pub fn set_bandwidth_cap(&self, mb_per_s: f64) {
        unsafe {
            ffi::nve_dma_set_bandwidth_cap(self.ptr, mb_per_s);
        }
    }
}

impl Drop for DmaRing {
    fn drop(&mut self) {
        unsafe {
            ffi::nve_dma_ring_destroy(self.ptr);
        }
    }
}

pub struct DmaEngine {
    pub ring: DmaRing,
    pub bandwidth_cap_mbps: f64,
    pub bytes_transferred: std::sync::atomic::AtomicU64,
    pub transfer_count: std::sync::atomic::AtomicU64,
}

impl DmaEngine {
    pub fn new(depth: usize) -> Self {
        let ring = DmaRing::new(depth, 16 * 1024 * 1024).unwrap();
        Self {
            ring,
            bandwidth_cap_mbps: 0.0,
            bytes_transferred: std::sync::atomic::AtomicU64::new(0),
            transfer_count: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub fn set_bandwidth_cap(&mut self, mbps: f64) {
        self.bandwidth_cap_mbps = mbps;
        self.ring.set_bandwidth_cap(mbps);
    }

    pub fn transfer(&self, src: &[u8], dst: &mut [u8]) -> Result<(i64, f64), NveError> {
        let start = std::time::Instant::now();
        let ticket = self.ring.submit(src, dst, 0)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        let bytes = src.len().min(dst.len());
        self.bytes_transferred
            .fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        self.transfer_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(ticket, bytes, ms = elapsed, "dma_transfer");
        metrics::counter!("nve_dma_transfers_total").increment(1);
        metrics::counter!("nve_dma_bytes_total").increment(bytes as u64);
        metrics::histogram!("nve_dma_latency_ms").record(elapsed);
        Ok((ticket, elapsed))
    }

    pub fn poll(&self) -> Vec<i64> {
        self.ring.poll(128)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dma_engine_create() {
        let engine = DmaEngine::new(1024);
        assert_eq!(engine.bandwidth_cap_mbps, 0.0);
    }

    #[test]
    fn test_dma_transfer() {
        let engine = DmaEngine::new(1024);
        let src = vec![42u8; 256];
        let mut dst = vec![0u8; 256];
        let (ticket, ms) = engine.transfer(&src, &mut dst).unwrap();
        assert!(ticket > 0);
        assert!(ms >= 0.0);
        assert_eq!(dst[0], 42);
    }

    #[test]
    fn test_dma_poll() {
        let engine = DmaEngine::new(1024);
        let src = vec![1u8; 128];
        let mut dst = vec![0u8; 128];
        engine.transfer(&src, &mut dst).unwrap();
        let completed = engine.poll();
        assert!(!completed.is_empty());
    }
}
