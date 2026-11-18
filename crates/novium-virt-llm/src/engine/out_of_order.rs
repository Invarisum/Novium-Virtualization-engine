//! Asynchronous multi-step scheduling with out-of-order completion.
//!
//! A request's work is split into ordered [`Step`]s (identified by `seq`). Steps
//! may be admitted to the scheduler ahead of time, dispatched as concurrency
//! slots free up, and completed in *any* order. Dependencies between steps are
//! expressed as step ids and are satisfied once the dependency has completed.
//!
//! Completion order is deliberately decoupled from delivery order: a small
//! per-request reorder buffer holds finished results whose predecessors are
//! still missing, so [`OooScheduler::ready_results`] only ever surfaces a
//! contiguous seq-ordered prefix. This preserves per-request token order even
//! when, for example, a `KvSwap` finishes long before the `PrefillChunk` it
//! follows.

use anyhow::{bail, Result};
use std::collections::{HashMap, HashSet};

/// The kind of work a scheduled step performs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepKind {
    PrefillChunk,
    Decode,
    ExpertFetch,
    KvSwap,
    Sample,
    Verify,
}

/// One unit of schedulable work.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// Globally unique step id (also used by `dependencies` and `StepResult`).
    pub id: u64,
    /// Request this step belongs to.
    pub req_id: u64,
    /// Per-request ordering key. Results are delivered in ascending `seq`.
    pub seq: u64,
    pub kind: StepKind,
    /// Estimated cost in milliseconds (used by [`critical_path`]).
    pub est_ms: f64,
    /// Ids of steps that must complete before this one may be issued.
    pub dependencies: Vec<u64>,
}

/// The outcome of a completed step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepResult {
    pub id: u64,
    pub ok: bool,
    pub output_tokens: Vec<u32>,
    pub ms: f64,
}

/// Scheduler counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OooStats {
    /// Steps dispatched at least once (in flight or completed).
    pub issued: usize,
    /// Steps that have completed (cumulative).
    pub completed: usize,
    /// Completed results held back behind an ordering gap.
    pub buffered: usize,
}

/// Out-of-order step scheduler with a bounded issue window and a per-request
/// reorder buffer.
pub struct OooScheduler {
    /// Submitted but not yet dispatched, in submission order.
    ready: Vec<Step>,
    /// Dispatched but not yet completed, keyed by step id.
    in_flight: HashMap<u64, Step>,
    /// Completed results, keyed by step id (cumulative).
    done: HashMap<u64, StepResult>,
    /// Next step id to hand out.
    next_id: u64,
    /// Maximum number of simultaneously in-flight steps.
    window: usize,
    /// Index of every submitted step's `(req_id, seq)` metadata. Needed because
    /// `StepResult` carries only the id, so ordered delivery must recover a
    /// completed step's request/sequence key from here.
    submitted: HashMap<u64, Step>,
}

impl OooScheduler {
    /// Create a scheduler that keeps at most `window` steps in flight at once.
    pub fn new(window: usize) -> Self {
        Self {
            ready: Vec::new(),
            in_flight: HashMap::new(),
            done: HashMap::new(),
            next_id: 0,
            window,
            submitted: HashMap::new(),
        }
    }

    /// Admit a step into the ready queue and return its assigned id.
    pub fn submit(
        &mut self,
        req_id: u64,
        seq: u64,
        kind: StepKind,
        est_ms: f64,
        deps: Vec<u64>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let step = Step {
            id,
            req_id,
            seq,
            kind,
            est_ms,
            dependencies: deps,
        };
        self.ready.push(step.clone());
        self.submitted.insert(id, step);
        id
    }

    /// Issue up to `window - in_flight` ready steps whose dependencies have all
    /// completed. Returned steps are removed from the ready queue and moved to
    /// `in_flight`, in submission order.
    pub fn dispatch(&mut self) -> Vec<Step> {
        let free = self.window.saturating_sub(self.in_flight.len());
        if free == 0 || self.ready.is_empty() {
            return Vec::new();
        }

        let mut picked = Vec::with_capacity(free.min(self.ready.len()));
        let mut keep = Vec::with_capacity(self.ready.len());
        for step in std::mem::take(&mut self.ready) {
            if picked.len() < free && can_issue(&step, &self.done) {
                picked.push(step);
            } else {
                keep.push(step);
            }
        }
        self.ready = keep;

        for step in &picked {
            self.in_flight.insert(step.id, step.clone());
        }
        picked
    }

    /// Record the result of an in-flight step. Completing the same step twice
    /// (or completing a step that was never dispatched) is an error.
    pub fn complete(&mut self, result: StepResult) -> Result<()> {
        if self.done.contains_key(&result.id) {
            bail!("step {} already completed", result.id);
        }
        if self.in_flight.remove(&result.id).is_none() {
            bail!("step {} is not in flight", result.id);
        }
        self.done.insert(result.id, result);
        Ok(())
    }

    /// Completed results for one request, ordered by ascending `seq`.
    ///
    /// A result whose earlier-seq peers have not completed yet is held back
    /// behind the gap; it becomes visible once the gap is filled. The query is
    /// non-destructive: repeated calls return the same contiguous prefix.
    pub fn ready_results(&self, req_id: u64) -> Vec<StepResult> {
        self.ordered_done_ids(req_id)
            .into_iter()
            .map(|id| self.done[&id].clone())
            .collect()
    }

    /// Snapshot of currently in-flight steps, ordered by id for determinism.
    pub fn in_flight(&self) -> Vec<Step> {
        let mut out: Vec<Step> = self.in_flight.values().cloned().collect();
        out.sort_by_key(|s| s.id);
        out
    }

    /// Scheduler counters.
    pub fn stats(&self) -> OooStats {
        let reqs: HashSet<u64> = self.submitted.values().map(|s| s.req_id).collect();
        let delivered: usize = reqs
            .iter()
            .map(|&req| self.ordered_done_ids(req).len())
            .sum();
        OooStats {
            issued: self.in_flight.len() + self.done.len(),
            completed: self.done.len(),
            buffered: self.done.len().saturating_sub(delivered),
        }
    }

    /// Ids of done steps for `req_id` forming a contiguous seq-ordered prefix.
    fn ordered_done_ids(&self, req_id: u64) -> Vec<u64> {
        let mut seq_ids: Vec<(u64, u64)> = self
            .submitted
            .values()
            .filter(|s| s.req_id == req_id)
            .map(|s| (s.seq, s.id))
            .collect();
        seq_ids.sort_by_key(|&(seq, id)| (seq, id));

        let mut ids = Vec::with_capacity(seq_ids.len());
        for (_, id) in seq_ids {
            if self.done.contains_key(&id) {
                ids.push(id);
            } else {
                // Gap: hold back this step and everything after it.
                break;
            }
        }
        ids
    }
}

/// Whether `step`'s dependencies have all completed. Presence in `done` (not
/// success) is what satisfies a dependency.
pub fn can_issue(step: &Step, done: &HashMap<u64, StepResult>) -> bool {
    step.dependencies.iter().all(|&dep| done.contains_key(&dep))
}

/// Estimate the longest dependency chain in `steps`, summing `est_ms` along it.
///
/// Dependencies not present in `steps` contribute zero. A cycle is broken by
/// treating the back-edge as zero rather than recursing forever.
pub fn critical_path(steps: &[Step]) -> f64 {
    fn visit(
        id: u64,
        by_id: &HashMap<u64, &Step>,
        memo: &mut HashMap<u64, f64>,
        visiting: &mut HashSet<u64>,
    ) -> f64 {
        if let Some(&cached) = memo.get(&id) {
            return cached;
        }
        if !visiting.insert(id) {
            return 0.0; // cycle back-edge
        }
        let step = match by_id.get(&id) {
            Some(step) => step,
            None => {
                visiting.remove(&id);
                return 0.0;
            }
        };
        let mut dep_max = 0.0;
        for &dep in &step.dependencies {
            if dep == id {
                continue;
            }
            let v = visit(dep, by_id, memo, visiting);
            if v > dep_max {
                dep_max = v;
            }
        }
        visiting.remove(&id);
        let total = step.est_ms + dep_max;
        memo.insert(id, total);
        total
    }

    let by_id: HashMap<u64, &Step> = steps.iter().map(|s| (s.id, s)).collect();
    let mut memo = HashMap::new();
    let mut visiting = HashSet::new();
    let mut best = 0.0;
    for step in steps {
        let v = visit(step.id, &by_id, &mut memo, &mut visiting);
        if v > best {
            best = v;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_result(id: u64, token: u32, ms: f64) -> StepResult {
        StepResult {
            id,
            ok: true,
            output_tokens: vec![token],
            ms,
        }
    }

    #[test]
    fn out_of_order_completion_preserves_per_request_order() {
        let mut s = OooScheduler::new(8);
        let ids: Vec<u64> = (0..4)
            .map(|seq| s.submit(7, seq, StepKind::Decode, 1.0, vec![]))
            .collect();
        let batch = s.dispatch();
        assert_eq!(batch.len(), 4);

        // Finish in a scrambled order: 2, 0, 3, 1.
        for (pos, token) in [(2usize, 20u32), (0, 0), (3, 30), (1, 10)] {
            s.complete(ok_result(ids[pos], token, 1.0)).unwrap();
        }

        let results = s.ready_results(7);
        assert_eq!(results.len(), 4);
        assert_eq!(results.iter().map(|r| r.id).collect::<Vec<_>>(), ids);
        assert_eq!(
            results
                .iter()
                .flat_map(|r| r.output_tokens.clone())
                .collect::<Vec<_>>(),
            vec![0, 10, 20, 30]
        );
        // Unknown requests have no results.
        assert!(s.ready_results(99).is_empty());
    }

    #[test]
    fn dependency_gating() {
        let mut s = OooScheduler::new(4);
        let a = s.submit(1, 0, StepKind::PrefillChunk, 5.0, vec![]);
        let b = s.submit(1, 1, StepKind::Decode, 1.0, vec![a]);

        let first = s.dispatch();
        assert_eq!(first.iter().map(|x| x.id).collect::<Vec<_>>(), vec![a]);
        assert!(s.dispatch().is_empty());

        // can_issue is a pure helper driven only by completed ids.
        let step_b = s.submitted[&b].clone();
        let mut done = HashMap::new();
        assert!(!can_issue(&step_b, &done));
        done.insert(a, ok_result(a, 0, 5.0));
        assert!(can_issue(&step_b, &done));

        s.complete(ok_result(a, 0, 5.0)).unwrap();
        let second = s.dispatch();
        assert_eq!(second.iter().map(|x| x.id).collect::<Vec<_>>(), vec![b]);
    }

    #[test]
    fn window_limit() {
        let mut s = OooScheduler::new(2);
        let ids: Vec<u64> = (0..5)
            .map(|i| s.submit(1, i, StepKind::KvSwap, 1.0, vec![]))
            .collect();

        assert_eq!(s.dispatch().len(), 2);
        assert_eq!(s.in_flight().len(), 2);
        assert!(s.dispatch().is_empty());

        // Freeing one slot admits exactly one more step.
        s.complete(ok_result(ids[0], 0, 1.0)).unwrap();
        let next = s.dispatch();
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].id, ids[2]);
        assert_eq!(s.in_flight().len(), 2);

        // A zero window admits nothing.
        let mut z = OooScheduler::new(0);
        z.submit(1, 0, StepKind::Decode, 1.0, vec![]);
        assert!(z.dispatch().is_empty());
    }

    #[test]
    fn buffered_gap() {
        let mut s = OooScheduler::new(4);
        let a = s.submit(3, 0, StepKind::PrefillChunk, 1.0, vec![]);
        let b = s.submit(3, 1, StepKind::Decode, 1.0, vec![]);
        let c = s.submit(3, 2, StepKind::Sample, 1.0, vec![]);
        s.dispatch();

        s.complete(ok_result(a, 1, 1.0)).unwrap();
        s.complete(ok_result(c, 3, 1.0)).unwrap(); // finishes before b

        // c is buffered behind the missing seq=1 step.
        let ready = s.ready_results(3);
        assert_eq!(ready.iter().map(|r| r.id).collect::<Vec<_>>(), vec![a]);
        assert_eq!(s.stats().buffered, 1);

        s.complete(ok_result(b, 2, 1.0)).unwrap();
        let ready = s.ready_results(3);
        assert_eq!(
            ready.iter().map(|r| r.id).collect::<Vec<_>>(),
            vec![a, b, c]
        );
        assert_eq!(s.stats().buffered, 0);
    }

    #[test]
    fn critical_path_longest_chain() {
        let steps = vec![
            Step {
                id: 1,
                req_id: 0,
                seq: 0,
                kind: StepKind::PrefillChunk,
                est_ms: 5.0,
                dependencies: vec![],
            },
            Step {
                id: 2,
                req_id: 0,
                seq: 1,
                kind: StepKind::ExpertFetch,
                est_ms: 7.0,
                dependencies: vec![1],
            },
            Step {
                id: 3,
                req_id: 0,
                seq: 2,
                kind: StepKind::Verify,
                est_ms: 11.0,
                dependencies: vec![2],
            },
            Step {
                id: 4,
                req_id: 1,
                seq: 0,
                kind: StepKind::Decode,
                est_ms: 10.0,
                dependencies: vec![],
            },
        ];
        // Chain 5+7+11=23 beats the independent 10ms step.
        assert!((critical_path(&steps) - 23.0).abs() < 1e-9);
        assert!((critical_path(&[]) - 0.0).abs() < 1e-9);

        // Missing dependencies contribute zero, and cycles do not hang.
        let cyclic = vec![
            Step {
                id: 10,
                req_id: 0,
                seq: 0,
                kind: StepKind::Decode,
                est_ms: 2.0,
                dependencies: vec![11, 999],
            },
            Step {
                id: 11,
                req_id: 0,
                seq: 1,
                kind: StepKind::Decode,
                est_ms: 3.0,
                dependencies: vec![10],
            },
        ];
        assert!((critical_path(&cyclic) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn stats_counters() {
        let mut s = OooScheduler::new(3);
        assert_eq!(s.stats(), OooStats::default());

        let a = s.submit(1, 0, StepKind::PrefillChunk, 1.0, vec![]);
        let b = s.submit(1, 1, StepKind::Decode, 1.0, vec![a]);
        assert_eq!(s.stats().issued, 0);

        s.dispatch();
        assert_eq!(s.stats().issued, 1);
        assert_eq!(s.stats().completed, 0);

        s.complete(ok_result(a, 0, 1.0)).unwrap();
        assert_eq!(s.stats().issued, 1);
        assert_eq!(s.stats().completed, 1);
        assert_eq!(s.stats().buffered, 0); // b is not submitted-as-done yet

        s.dispatch();
        assert_eq!(s.stats().issued, 2);
        s.complete(ok_result(b, 1, 1.0)).unwrap();
        assert_eq!(s.stats().completed, 2);
        assert_eq!(s.stats().buffered, 0);
        assert_eq!(s.ready_results(1).len(), 2);
    }

    #[test]
    fn duplicate_completion_is_an_error() {
        let mut s = OooScheduler::new(1);
        let a = s.submit(1, 0, StepKind::Decode, 1.0, vec![]);
        s.dispatch();

        s.complete(ok_result(a, 0, 1.0)).unwrap();
        let err = s.complete(ok_result(a, 0, 1.0)).unwrap_err();
        assert!(err.to_string().contains("already completed"));

        // Never-dispatched steps cannot be completed either.
        let b = s.submit(1, 1, StepKind::Decode, 1.0, vec![]);
        assert!(s.complete(ok_result(b, 1, 1.0)).is_err());
    }
}
