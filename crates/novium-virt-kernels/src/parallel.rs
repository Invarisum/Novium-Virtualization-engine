//! Async priority-scheduled CPU worker pool for inference kernels.
//!
//! Each worker owns two lock-free mpsc channels: an urgent lane for decode work
//! and a normal lane for prefill work. A worker drains urgent jobs first, then
//! normal, so a decode request queued behind a long prefill is served without
//! waiting for the whole prefill batch. Callers can submit a batch and either
//! block on it (`parallel_run`) or keep the returned handle (`submit`) and wait
//! later — that is the async interface used by the overlap scheduler.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type JobFn = Box<dyn FnOnce() + Send + 'static>;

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

struct Lane {
    urgent: Sender<JobFn>,
    normal: Sender<JobFn>,
}

struct Scheduler {
    lanes: Vec<Lane>,
    size: usize,
}

impl Scheduler {
    fn new(n: usize) -> Self {
        let n = n.max(1);
        let mut lanes = Vec::with_capacity(n);
        for w in 0..n {
            let (urgent_tx, urgent_rx) = mpsc::channel::<JobFn>();
            let (normal_tx, normal_rx) = mpsc::channel::<JobFn>();
            std::thread::Builder::new()
                .name(format!("nve-cpu{w}"))
                .spawn(move || loop {
                    // Never block on the urgent lane: normal work must still
                    // run when no decode job is pending. Poll urgent without
                    // blocking, then fall back to a blocking wait on normal.
                    let job = match urgent_rx.try_recv() {
                        Ok(j) => j,
                        Err(_) => match normal_rx.recv() {
                            Ok(j) => j,
                            Err(_) => {
                                // Normal sender dropped; check urgent once more
                                // before exiting.
                                match urgent_rx.recv() {
                                    Ok(j) => j,
                                    Err(_) => break,
                                }
                            }
                        },
                    };
                    job();
                })
                .expect("spawn nve CPU worker");
            lanes.push(Lane {
                urgent: urgent_tx,
                normal: normal_tx,
            });
        }
        Self { lanes, size: n }
    }

    fn dispatch<F: FnOnce() + Send + 'static>(
        &self,
        slot: usize,
        urgent: bool,
        job: F,
        batch: Arc<Batch>,
    ) {
        let wrapped: JobFn = Box::new(move || {
            job();
            batch.one_finished();
        });
        let lane = &self.lanes[slot % self.size];
        let tx = if urgent { &lane.urgent } else { &lane.normal };
        tx.send(wrapped).expect("nve CPU worker disappeared");
    }
}

static SCHED: OnceLock<Scheduler> = OnceLock::new();

fn scheduler(threads: usize) -> &'static Scheduler {
    SCHED.get_or_init(|| Scheduler::new(threads))
}

/// Submit a batch asynchronously. `priority > 0` uses the urgent lane.
/// Returns a handle whose `wait()` blocks until all jobs complete.
pub fn submit<F>(priority: i32, jobs: impl IntoIterator<Item = F>) -> Arc<Batch>
where
    F: FnOnce() + Send + 'static,
{
    let sched = scheduler(3);
    let jobs: Vec<F> = jobs.into_iter().collect();
    let batch = Batch::new(jobs.len());
    let urgent = priority > 0;
    for (slot, job) in jobs.into_iter().enumerate() {
        sched.dispatch(slot, urgent, job, batch.clone());
    }
    batch
}

/// Submit a batch and block until it completes. The scheduler worker count is
/// fixed on first call; `threads` must be consistent across callers.
pub fn parallel_run<F>(threads: usize, priority: i32, jobs: impl IntoIterator<Item = F>)
where
    F: FnOnce() + Send + 'static,
{
    scheduler(threads);
    submit(priority, jobs).wait();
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
