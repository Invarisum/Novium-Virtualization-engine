//! Async priority-scheduled CPU worker pool for inference kernels.
//!
//! A single channel per worker avoids the classic two-channel wakeup bug:
//! workers block on one `recv()`, so a job submitted later always wakes them.
//! When a worker wakes it drains all currently pending jobs and runs the
//! highest-priority ones first, so a decode request queued behind prefill work
//! is served as soon as a worker is free. `submit` returns a batch handle
//! immediately; `parallel_run` blocks until its batch is complete.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type JobFn = Box<dyn FnOnce() + Send + 'static>;

struct Work {
    priority: i32,
    func: JobFn,
}

/// Per-batch completion state — each submitter waits on its own batch.
pub struct Batch {
    remaining: AtomicUsize,
    done: Mutex<bool>,
    cv: Condvar,
}

impl Batch {
    fn new(n: usize) -> Arc<Self> {
        Arc::new(Self {
            remaining: AtomicUsize::new(n),
            done: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    fn one_finished(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            *self.done.lock().unwrap() = true;
            self.cv.notify_all();
        }
    }

    /// Block until every job in this batch has finished.
    pub fn wait(&self) {
        let mut done = self.done.lock().unwrap();
        while !*done {
            done = self.cv.wait(done).unwrap();
        }
    }

    pub fn is_done(&self) -> bool {
        self.remaining.load(Ordering::Acquire) == 0
    }
}

struct Scheduler {
    senders: Vec<Sender<Work>>,
    size: usize,
}

impl Scheduler {
    fn new(n: usize) -> Self {
        let n = n.max(1);
        let mut senders = Vec::with_capacity(n);
        for w in 0..n {
            let (tx, rx): (Sender<Work>, Receiver<Work>) = mpsc::channel();
            std::thread::Builder::new()
                .name(format!("nve-cpu{w}"))
                .spawn(move || worker_loop(rx))
                .expect("spawn nve CPU worker");
            senders.push(tx);
        }
        Self { senders, size: n }
    }

    fn dispatch<F: FnOnce() + Send + 'static>(
        &self,
        slot: usize,
        priority: i32,
        job: F,
        batch: Arc<Batch>,
    ) {
        let wrapped: JobFn = Box::new(move || {
            job();
            batch.one_finished();
        });
        self.senders[slot % self.size]
            .send(Work {
                priority,
                func: wrapped,
            })
            .expect("nve CPU worker disappeared");
    }
}

fn worker_loop(rx: Receiver<Work>) {
    loop {
        // Blocking recv on one channel means a late-submitted job always wakes
        // a worker (the two-channel version could sleep forever on the wrong
        // lane).
        let first = match rx.recv() {
            Ok(w) => w,
            Err(_) => break,
        };
        let mut pending = vec![first];
        while let Ok(w) = rx.try_recv() {
            pending.push(w);
        }
        // Highest priority (decode = 1) runs ahead of normal (prefill = 0).
        pending.sort_by(|a, b| b.priority.cmp(&a.priority));
        for work in pending {
            (work.func)();
        }
    }
}

static SCHED: OnceLock<Scheduler> = OnceLock::new();

fn scheduler(threads: usize) -> &'static Scheduler {
    SCHED.get_or_init(|| Scheduler::new(threads))
}

/// Submit a batch asynchronously. `priority > 0` is the urgent decode lane.
/// Returns a handle whose `wait()` blocks until all jobs complete.
pub fn submit<F>(priority: i32, jobs: impl IntoIterator<Item = F>) -> Arc<Batch>
where
    F: FnOnce() + Send + 'static,
{
    let sched = scheduler(3);
    let jobs: Vec<F> = jobs.into_iter().collect();
    let batch = Batch::new(jobs.len());
    for (slot, job) in jobs.into_iter().enumerate() {
        sched.dispatch(slot, priority, job, batch.clone());
    }
    batch
}

/// Low-overhead synchronous barrier pool. The mpsc + Mutex/Condvar scheduler
/// costs ~37 µs per batch; with ~168 matvec batches per decoded token that is
/// several ms of pure overhead. This pool uses one job slot per worker plus a
/// generation counter and spin/yield wait, cutting dispatch to a few µs.
mod fast {
    use super::*;
    use std::sync::atomic::AtomicU64;
    struct JobSlot {
        jobs: Mutex<Vec<JobFn>>,
    }
    struct FastPool {
        slots: Vec<JobSlot>,
        generation: AtomicU64,
        done: AtomicUsize,
        cv: Condvar,
        lock: Mutex<()>,
    }
    static FAST: OnceLock<&'static FastPool> = OnceLock::new();
    fn pool(threads: usize) -> &'static FastPool {
        *FAST.get_or_init(|| {
            let threads = threads.max(1);
            let mut slots = Vec::with_capacity(threads);
            for _ in 0..threads {
                slots.push(JobSlot {
                    jobs: Mutex::new(Vec::new()),
                });
            }
            let p = Arc::new(FastPool {
                slots,
                generation: AtomicU64::new(0),
                done: AtomicUsize::new(0),
                cv: Condvar::new(),
                lock: Mutex::new(()),
            });
            for w in 0..threads {
                let shared = p.clone();
                std::thread::Builder::new()
                    .name(format!("nve-fast{w}"))
                    .spawn(move || {
                        let raw = Arc::into_raw(shared) as *const FastPool;
                        worker(unsafe { &*raw }, w)
                    })
                    .expect("spawn nve fast worker");
            }
            let ptr = Arc::into_raw(p) as *const FastPool;
            unsafe { &*ptr }
        })
    }
    fn worker(pool: &'static FastPool, slot: usize) {
        let mut seen = 0u64;
        loop {
            let g = pool.generation.load(Ordering::Acquire);
            if g == seen {
                // Hold the lock while re-checking generation to avoid a lost
                // wakeup: the submitter bumps `generation` under this lock.
                let guard = pool.lock.lock().unwrap();
                if pool.generation.load(Ordering::Acquire) == seen {
                    let _reacquired = pool.cv.wait(guard).unwrap();
                }
                continue;
            }
            let jobs = std::mem::take(&mut *pool.slots[slot].jobs.lock().unwrap());
            for j in jobs {
                j();
            }
            pool.done.fetch_add(1, Ordering::Release);
            seen = g;
        }
    }
    pub fn run<F>(threads: usize, jobs: impl IntoIterator<Item = F>)
    where
        F: FnOnce() + Send + 'static,
    {
        let pool = pool(threads);
        let n = pool.slots.len();
        let all: Vec<JobFn> = jobs.into_iter().map(|j| Box::new(j) as JobFn).collect();
        // Round-robin so every worker gets a balanced share; workers drain
        // their whole slot on each generation.
        let mut queues: Vec<Vec<JobFn>> = (0..n).map(|_| Vec::new()).collect();
        for (k, job) in all.into_iter().enumerate() {
            queues[k % n].push(job);
        }
        for (slot, queue) in pool.slots.iter().zip(queues) {
            *slot.jobs.lock().unwrap() = queue;
        }
        pool.done.store(0, Ordering::Relaxed);
        {
            let _guard = pool.lock.lock().unwrap();
            pool.generation.fetch_add(1, Ordering::Release);
        }
        pool.cv.notify_all();
        while pool.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
    }
}

/// Submit a batch and block until it completes using the low-overhead barrier
/// pool. `priority` is ignored here (all synchronous batches run immediately).
pub fn parallel_run<F>(threads: usize, _priority: i32, jobs: impl IntoIterator<Item = F>)
where
    F: FnOnce() + Send + 'static,
{
    fast::run(threads, jobs);
}

/// Raw-pointer wrapper for safely moving a slice view into a pooled job.
/// The caller must guarantee the pointed-to memory outlives the job batch.
#[derive(Clone, Copy)]
pub struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}

impl<T> SendPtr<T> {
    pub fn new(p: *mut T) -> Self {
        Self(p)
    }
    pub fn get(self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub struct SendConstPtr<T>(*const T);
unsafe impl<T> Send for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    pub fn new(p: *const T) -> Self {
        Self(p)
    }
    pub fn get(self) -> *const T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_completes_after_all_jobs() {
        let counter = Arc::new(AtomicUsize::new(0));
        let mut jobs = Vec::new();
        for _ in 0..24 {
            let c = counter.clone();
            jobs.push(move || {
                c.fetch_add(1, Ordering::SeqCst);
            });
        }
        let batch = submit(0, jobs);
        batch.wait();
        assert_eq!(counter.load(Ordering::SeqCst), 24);
        assert!(batch.is_done());
    }

    #[test]
    fn parallel_run_processes_all_jobs() {
        let counter = Arc::new(AtomicUsize::new(0));
        let mut jobs = Vec::new();
        for _ in 0..60 {
            let c = counter.clone();
            jobs.push(move || {
                c.fetch_add(1, Ordering::SeqCst);
            });
        }
        parallel_run(3, 0, jobs);
        assert_eq!(counter.load(Ordering::SeqCst), 60);
    }
}
