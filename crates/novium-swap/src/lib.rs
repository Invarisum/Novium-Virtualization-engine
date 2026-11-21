//! Asynchronous, tiered KV/layer swapping and CPU offload scheduling for the
//! Novium virtualization engine.
//!
//! Work is traded for capacity: when GPU memory runs out, pages are spilled to
//! host RAM and then to SSD, and reloaded on demand. A pool of std worker
//! threads drains a priority queue so that [`SwapManager::submit`] never blocks
//! the caller, while [`SwapManager::poll`] returns completed transfers. Host
//! pages are tracked with an LRU policy so [`SwapManager::evict_host_to_ssd`]
//! can reclaim the coldest memory first.
//!
//! No async runtime is used; all concurrency is built from `std::thread`,
//! `std::sync::mpsc` and `Mutex`/`Condvar`.

pub mod manager;

#[cfg(test)]
mod tests;

pub use manager::{
    DeviceCopy, OffloadPolicy, SwapManager, SwapRequest, SwapResult, SwapStats, Tier,
};
