//! Minimal persistent worker pool for CPU inference matvecs.
//!
//! Spawning a fresh `std::thread::scope` worker for every matvec (hundreds per
//! token) costs far more than the dots themselves. A fixed set of long-lived
//! workers is reused instead; jobs are dispatched round-robin and the caller
//! waits on a counter/condvar until the whole batch finishes.

use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = Box<dyn FnOnce() + Send + 'static>;

struct Pool {
    senders: Vec<Sender<Job>>,
    done: Arc<(Mutex<usize>, Condvar)>,
    size: usize,
}

impl Pool {
    fn new(n: usize) -> Self {
        let n = n.max(1);
        let done = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut senders = Vec::with_capacity(n);
        for _ in 0..n {
            let (tx, rx) = mpsc::channel::<Job>();
            let done = done.clone();
            std::thread::Builder::new()
                .name("nve-matvec".into())
                .spawn(move || {
                    for job in rx {
                        job();
                        let (lock, cvar) = &*done;
                        *lock.lock().unwrap() += 1;
                        cvar.notify_one();
                    }
                })
                .expect("spawn nve-matvec worker");
            senders.push(tx);
        }
        Self {
            senders,
            done,
            size: n,
        }
    }

    /// Dispatch one job to worker `slot` (module the pool size).
    fn dispatch<F: FnOnce() + Send + 'static>(&self, slot: usize, job: F) {
        self.senders[slot % self.size]
            .send(Box::new(job) as Job)
            .expect("matvec worker disappeared");
    }

    /// Wait until `count` dispatched jobs have completed and reset the counter.
    fn wait(&self, count: usize) {
        let (lock, cvar) = &*self.done;
        let mut completed = lock.lock().unwrap();
        while *completed < count {
            completed = cvar.wait(completed).unwrap();
        }
        *completed = 0;
    }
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

static POOL: OnceLock<Pool> = OnceLock::new();

/// Run `jobs` independent closures on the shared pool and wait for all of them.
/// The pool size is fixed on first use; `threads` must not change afterwards.
pub fn parallel_run<F>(threads: usize, jobs: impl IntoIterator<Item = F>)
where
    F: FnOnce() + Send + 'static,
{
    let pool = POOL.get_or_init(|| Pool::new(threads));
    let mut count = 0usize;
    for (slot, job) in jobs.into_iter().enumerate() {
        pool.dispatch(slot, job);
        count += 1;
    }
    pool.wait(count);
}
