//! Tiered swap manager built from std threads, a priority queue and a result
//! channel. Workers perform the (possibly slow) byte moves off the caller's
//! thread; all shared bookkeeping lives behind one mutex.

use anyhow::{bail, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Physical tier a page currently lives on, or is moving between.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    /// Device (GPU) memory.
    Gpu,
    /// Host RAM.
    Host,
    /// Local SSD backing store.
    Ssd,
}

impl Tier {
    /// Short, stable label used in logs and error messages.
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Gpu => "gpu",
            Tier::Host => "host",
            Tier::Ssd => "ssd",
        }
    }
}

impl std::fmt::Display for Tier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A request to move a page between two tiers.
///
/// Inline `payload` data is used to emulate the byte movement for Gpu<->Host
/// transfers (there are no real device pointers in this crate). For
/// Host<->Ssd transfers the bytes come from the manager's host page table or
/// from the backing file instead.
#[derive(Debug, Clone)]
pub struct SwapRequest {
    /// Stable identifier; also used as the backing file name (`swap-{id}.bin`).
    pub id: u64,
    /// Number of bytes to move.
    pub bytes: usize,
    /// Source tier.
    pub from: Tier,
    /// Destination tier.
    pub to: Tier,
    /// Urgent requests are placed at the head of the queue.
    pub urgent: bool,
    /// Inline bytes for Gpu<->Host moves (and optional validation data).
    pub payload: Option<Vec<u8>>,
}

/// Outcome of a processed [`SwapRequest`].
#[derive(Debug, Clone, PartialEq)]
pub struct SwapResult {
    pub id: u64,
    /// Number of bytes actually moved (or requested, on failure).
    pub bytes: usize,
    /// Wall-clock processing time in milliseconds.
    pub ms: f64,
    /// `true` when the transfer completed successfully.
    pub ok: bool,
    /// Human-readable failure reason, if any.
    pub error: Option<String>,
}

/// Point-in-time snapshot of the manager's counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapStats {
    pub completed: u64,
    pub failed: u64,
    pub bytes_moved: usize,
    pub host_bytes: usize,
    pub inflight: usize,
}

/// Backend hook for the real device copy.
///
/// This crate only emulates Gpu<->Host movement. A backend that owns the
/// device supplies a callback via [`SwapManager::new_with_copy`]; it is invoked
/// for every transfer that touches the Gpu tier, with the source tier, the
/// destination tier and the bytes being moved. Returning `Err` fails the
/// corresponding swap request.
pub type DeviceCopy = Arc<dyn Fn(Tier, Tier, &[u8]) -> Result<()> + Send + Sync>;

/// A host-resident page, tracked for LRU eviction.
#[derive(Debug)]
struct HostPage {
    data: Vec<u8>,
    bytes: usize,
    /// Monotonic access stamp; smaller means colder.
    last_access: u64,
}

/// All mutable state shared between the manager and its worker threads.
#[derive(Debug, Default)]
struct SharedState {
    queue: VecDeque<SwapRequest>,
    inflight: usize,
    completed: u64,
    failed: u64,
    bytes_moved: usize,
    host_bytes: usize,
    host_pages: HashMap<u64, HostPage>,
    tick: u64,
    stopped: bool,
}

/// Asynchronous swap manager. See the crate-level docs for the capacity /
/// latency trade-off it implements.
pub struct SwapManager {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    result_rx: Receiver<SwapResult>,
    ssd_dir: PathBuf,
    handles: Vec<JoinHandle<()>>,
    stopped: bool,
}

impl SwapManager {
    /// Create a manager with no device-copy callback (pure emulation).
    pub fn new(host_budget_bytes: usize, ssd_dir: PathBuf, workers: usize) -> Self {
        Self::build(host_budget_bytes, ssd_dir, workers, None)
    }

    /// Create a manager whose GPU transfers are executed by `copy`.
    pub fn new_with_copy(
        host_budget_bytes: usize,
        ssd_dir: PathBuf,
        workers: usize,
        copy: DeviceCopy,
    ) -> Self {
        Self::build(host_budget_bytes, ssd_dir, workers, Some(copy))
    }

    fn build(
        host_budget_bytes: usize,
        ssd_dir: PathBuf,
        workers: usize,
        device_copy: Option<DeviceCopy>,
    ) -> Self {
        let _ = std::fs::create_dir_all(&ssd_dir);
        let shared = Arc::new((Mutex::new(SharedState::default()), Condvar::new()));
        let (result_tx, result_rx) = mpsc::channel::<SwapResult>();

        let workers = workers.max(1);
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            let shared = Arc::clone(&shared);
            let ssd_dir = ssd_dir.clone();
            let tx = result_tx.clone();
            let device_copy = device_copy.clone();
            let handle = thread::Builder::new()
                .name(format!("nve-swap-{i}"))
                .spawn(move || worker_loop(shared, ssd_dir, host_budget_bytes, device_copy, tx))
                .expect("spawn swap worker");
            handles.push(handle);
        }

        Self {
            shared,
            result_rx,
            ssd_dir,
            handles,
            stopped: false,
        }
    }

    /// Enqueue a swap request without waiting for its completion.
    ///
    /// Urgent requests are pushed to the head of the queue so the next worker
    /// picks them up first.
    pub fn submit(&self, req: SwapRequest) -> Result<()> {
        {
            let mut state = self.shared.0.lock().unwrap();
            if state.stopped {
                bail!("swap manager is shut down");
            }
            state.inflight += 1;
            if req.urgent {
                state.queue.push_front(req);
            } else {
                state.queue.push_back(req);
            }
        }
        self.shared.1.notify_one();
        Ok(())
    }

    /// Drain and return every result produced since the last call to `poll`.
    pub fn poll(&self) -> Vec<SwapResult> {
        let mut out = Vec::new();
        while let Ok(result) = self.result_rx.try_recv() {
            out.push(result);
        }
        if !out.is_empty() {
            let mut state = self.shared.0.lock().unwrap();
            state.inflight = state.inflight.saturating_sub(out.len());
        }
        out
    }

    /// Number of submitted requests whose result has not been collected yet
    /// (queued, in progress, or finished but not yet polled).
    pub fn inflight(&self) -> usize {
        self.shared.0.lock().unwrap().inflight
    }

    /// Bytes currently resident in host RAM.
    pub fn host_bytes(&self) -> usize {
        self.shared.0.lock().unwrap().host_bytes
    }

    /// Snapshot of all counters.
    pub fn stats(&self) -> SwapStats {
        let state = self.shared.0.lock().unwrap();
        SwapStats {
            completed: state.completed,
            failed: state.failed,
            bytes_moved: state.bytes_moved,
            host_bytes: state.host_bytes,
            inflight: state.inflight,
        }
    }

    /// Evict the coldest host pages to SSD until at most `max_bytes` have been
    /// reclaimed. Returns the number of bytes actually evicted.
    pub fn evict_host_to_ssd(&mut self, max_bytes: usize) -> Result<usize> {
        if self.stopped {
            bail!("swap manager is shut down");
        }
        if max_bytes == 0 {
            return Ok(0);
        }

        let mut state = self.shared.0.lock().unwrap();
        let mut pages: Vec<(u64, u64)> = state
            .host_pages
            .iter()
            .map(|(id, page)| (*id, page.last_access))
            .collect();
        pages.sort_by_key(|(_, stamp)| *stamp);

        let mut evicted = 0usize;
        for (id, _) in pages {
            if evicted >= max_bytes {
                break;
            }
            let bytes = state.host_pages.get(&id).map(|p| p.bytes).unwrap_or(0);
            if let Some(page) = state.host_pages.get(&id) {
                write_ssd(&self.ssd_dir, id, &page.data)
                    .with_context(|| format!("evict host page {id} to ssd"))?;
            }
            state.host_pages.remove(&id);
            state.host_bytes = state.host_bytes.saturating_sub(bytes);
            state.bytes_moved += bytes;
            evicted += bytes;
        }
        Ok(evicted)
    }

    /// Stop accepting work, drain every queued request and join all workers.
    /// Results remain available through [`SwapManager::poll`] afterwards.
    /// Calling this more than once is harmless.
    pub fn shutdown(&mut self) {
        if self.stopped {
            return;
        }
        {
            let mut state = self.shared.0.lock().unwrap();
            state.stopped = true;
        }
        self.shared.1.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
        self.stopped = true;
    }
}

impl Drop for SwapManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Worker entry point: pop requests (urgent first), process them off-lock and
/// deliver results through the channel.
fn worker_loop(
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    ssd_dir: PathBuf,
    host_budget_bytes: usize,
    device_copy: Option<DeviceCopy>,
    tx: Sender<SwapResult>,
) {
    loop {
        let req = {
            let mut state = shared.0.lock().unwrap();
            while state.queue.is_empty() && !state.stopped {
                state = shared.1.wait(state).unwrap();
            }
            if state.stopped && state.queue.is_empty() {
                break;
            }
            match state.queue.pop_front() {
                Some(req) => req,
                None => break,
            }
        };

        let result = process(req, &shared, &ssd_dir, host_budget_bytes, &device_copy);
        if tx.send(result).is_err() {
            // Receiver gone (manager dropped); no point continuing.
            break;
        }
    }
}

/// Execute a single swap request and update the shared bookkeeping.
fn process(
    req: SwapRequest,
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    ssd_dir: &PathBuf,
    host_budget_bytes: usize,
    device_copy: &Option<DeviceCopy>,
) -> SwapResult {
    let start = Instant::now();
    let mut error: Option<String> = None;
    let mut moved = 0usize;

    match (req.from, req.to) {
        (Tier::Gpu, Tier::Host) => {
            let payload = req.payload.clone().unwrap_or_default();
            if payload.len() < req.bytes {
                error = Some(format!(
                    "payload has {} bytes, expected {} for request {}",
                    payload.len(),
                    req.bytes,
                    req.id
                ));
            } else if let Err(err) = run_device_copy(device_copy, req.from, req.to, &payload) {
                error = Some(err);
            } else {
                let data = payload[..req.bytes].to_vec();
                let mut state = shared.0.lock().unwrap();
                insert_host_page(&mut state, req.id, data);
                enforce_budget(&mut state, ssd_dir, host_budget_bytes, req.id);
                moved = req.bytes;
            }
        }
        (Tier::Host, Tier::Ssd) => {
            let data = {
                let state = shared.0.lock().unwrap();
                state.host_pages.get(&req.id).map(|p| p.data.clone())
            };
            match data {
                Some(data) if data.len() >= req.bytes => match write_ssd(ssd_dir, req.id, &data) {
                    Ok(()) => {
                        let mut state = shared.0.lock().unwrap();
                        remove_host_page(&mut state, req.id);
                        moved = data.len();
                    }
                    Err(err) => error = Some(format!("ssd write failed: {err:#}")),
                },
                Some(data) => {
                    error = Some(format!(
                        "host page {} has {} bytes, expected {}",
                        req.id,
                        data.len(),
                        req.bytes
                    ))
                }
                None => error = Some(format!("no host page {} to spill", req.id)),
            }
        }
        (Tier::Ssd, Tier::Host) => match read_ssd(ssd_dir, req.id) {
            Ok(data) => {
                let mut state = shared.0.lock().unwrap();
                insert_host_page(&mut state, req.id, data);
                enforce_budget(&mut state, ssd_dir, host_budget_bytes, req.id);
                moved = state.host_pages.get(&req.id).map(|p| p.bytes).unwrap_or(0);
            }
            Err(err) => error = Some(format!("ssd read failed: {err:#}")),
        },
        (Tier::Host, Tier::Gpu) => {
            let found = {
                let mut state = shared.0.lock().unwrap();
                if state.host_pages.contains_key(&req.id) {
                    state.tick = state.tick.wrapping_add(1);
                    let tick = state.tick;
                    let page = state.host_pages.get_mut(&req.id).unwrap();
                    page.last_access = tick;
                    Some(page.data.clone())
                } else {
                    None
                }
            };
            let data = found.or_else(|| req.payload.clone());
            match data {
                Some(data) if data.len() >= req.bytes => {
                    if let Err(err) = run_device_copy(device_copy, req.from, req.to, &data) {
                        error = Some(err);
                    } else {
                        moved = req.bytes;
                    }
                }
                Some(data) => {
                    error = Some(format!(
                        "page {} has {} bytes, expected {}",
                        req.id,
                        data.len(),
                        req.bytes
                    ))
                }
                None => error = Some(format!("no data for host->gpu request {}", req.id)),
            }
        }
        (from, to) => error = Some(format!("unsupported tier transition {from} -> {to}")),
    }

    {
        let mut state = shared.0.lock().unwrap();
        if error.is_none() {
            state.completed += 1;
            state.bytes_moved += moved;
        } else {
            state.failed += 1;
        }
    }

    let ok = error.is_none();
    SwapResult {
        id: req.id,
        bytes: if ok { moved } else { req.bytes },
        ms: start.elapsed().as_secs_f64() * 1000.0,
        ok,
        error,
    }
}

/// Invoke the optional backend copy callback, returning its error as a string.
fn run_device_copy(
    device_copy: &Option<DeviceCopy>,
    from: Tier,
    to: Tier,
    data: &[u8],
) -> std::result::Result<(), String> {
    if let Some(copy) = device_copy {
        copy(from, to, data).map_err(|err| format!("device copy {from} -> {to} failed: {err:#}"))
    } else {
        Ok(())
    }
}

/// Insert (or replace) a host page and update byte accounting.
fn insert_host_page(state: &mut SharedState, id: u64, data: Vec<u8>) -> usize {
    state.tick = state.tick.wrapping_add(1);
    let tick = state.tick;
    let bytes = data.len();
    if let Some(old) = state.host_pages.insert(
        id,
        HostPage {
            data,
            bytes,
            last_access: tick,
        },
    ) {
        state.host_bytes = state.host_bytes.saturating_sub(old.bytes);
    }
    state.host_bytes = state.host_bytes.saturating_add(bytes);
    bytes
}

/// Remove a host page and update byte accounting.
fn remove_host_page(state: &mut SharedState, id: u64) -> Option<Vec<u8>> {
    let page = state.host_pages.remove(&id)?;
    state.host_bytes = state.host_bytes.saturating_sub(page.bytes);
    Some(page.data)
}

/// Keep the host working set within budget by spilling cold pages to SSD.
/// The page identified by `keep_id` (just inserted) is never evicted here.
fn enforce_budget(state: &mut SharedState, ssd_dir: &PathBuf, budget: usize, keep_id: u64) {
    if state.host_bytes <= budget {
        return;
    }
    let mut pages: Vec<(u64, u64)> = state
        .host_pages
        .iter()
        .filter(|(id, _)| **id != keep_id)
        .map(|(id, page)| (*id, page.last_access))
        .collect();
    pages.sort_by_key(|(_, stamp)| *stamp);

    let mut excess = state.host_bytes - budget;
    for (id, _) in pages {
        if excess == 0 {
            break;
        }
        let bytes = state.host_pages.get(&id).map(|p| p.bytes).unwrap_or(0);
        if let Some(page) = state.host_pages.get(&id) {
            if let Err(err) = write_ssd(ssd_dir, id, &page.data) {
                // Capacity is more important than perfect persistence here:
                // drop the page regardless so host memory is reclaimed.
                tracing::warn!(error = %err, id, "budget eviction: ssd write failed");
            }
        }
        state.host_pages.remove(&id);
        state.host_bytes = state.host_bytes.saturating_sub(bytes);
        state.bytes_moved += bytes;
        excess = excess.saturating_sub(bytes);
    }
}

fn swap_path(ssd_dir: &PathBuf, id: u64) -> PathBuf {
    ssd_dir.join(format!("swap-{id}.bin"))
}

fn write_ssd(ssd_dir: &PathBuf, id: u64, data: &[u8]) -> Result<()> {
    std::fs::create_dir_all(ssd_dir)?;
    std::fs::write(swap_path(ssd_dir, id), data)?;
    Ok(())
}

fn read_ssd(ssd_dir: &PathBuf, id: u64) -> Result<Vec<u8>> {
    Ok(std::fs::read(swap_path(ssd_dir, id))?)
}

/// Heuristic CPU-offload scheduler deciding whether a tensor/KV block should
/// leave the GPU for host RAM (or SSD) given pressure and idleness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffloadPolicy {
    pub host_budget_bytes: usize,
    pub ssd_budget_bytes: usize,
    pub prefer_gpu_for_decode: bool,
}

impl OffloadPolicy {
    /// An idle window at least this long makes a block "cold" and eligible for
    /// offload even when GPU memory is otherwise available.
    pub const IDLE_THRESHOLD_MS: u64 = 100;

    /// Decide whether `bytes` should be moved off the GPU.
    ///
    /// Rules, in priority order:
    /// 1. If it does not fit in free GPU memory, offload.
    /// 2. If it has been idle long enough to be cold, offload.
    /// 3. Decode-hot blocks stay on the GPU when `prefer_gpu_for_decode`.
    /// 4. Otherwise offload when host RAM cannot absorb it (spilling to SSD).
    pub fn should_offload(&self, bytes: usize, free_gpu: usize, idle_ms: u64) -> bool {
        if free_gpu < bytes {
            return true;
        }
        if idle_ms >= Self::IDLE_THRESHOLD_MS {
            return true;
        }
        if self.prefer_gpu_for_decode {
            return false;
        }
        if bytes > self.host_budget_bytes {
            return true;
        }
        bytes > self.ssd_budget_bytes
    }
}
