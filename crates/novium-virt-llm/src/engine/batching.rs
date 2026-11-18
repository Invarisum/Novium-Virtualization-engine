//! Runtime-selectable batching strategies.
//!
//! The crate already ships a concrete continuous-batching scheduler in
//! [`crate::engine::batch`]. This module is a small, side-effect-free *catalog*
//! of planning policies: given a waiting queue and a running set, a strategy
//! produces a [`BatchDecision`] describing which requests to admit, how to
//! split their prefill, which running requests to decode together, and which
//! running requests to preempt.
//!
//! Every policy is deterministic: waiting and running requests are ordered by
//! `(priority desc, id asc)` before any decision is made, and all tie-breaks
//! are explicit. The planner never touches engine state; it is safe to call
//! from tests, simulations or a live scheduler tick.

use anyhow::{anyhow, bail, Result};

/// A batching technique selectable at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchStrategy {
    /// Wait for a full group before launching a batch.
    Static,
    /// Admit as slots free; decode all running requests in one batch.
    Continuous,
    /// Cap prefill tokens per iteration and interleave decode batches.
    ChunkedPrefill,
    /// Exact token budget with lowest-priority preemption when over budget.
    IterationLevel,
    /// Admit short prompts plus one long prompt per tick.
    Selective,
    /// Split decode work into fixed-size micro-batches.
    MicroBatch,
    /// Group requests by a stand-in prefix hash for shared verification.
    SpeculativeAssist,
    /// Multiply each request into beam slots within the batch limit.
    BeamParallel,
}

/// A request known to the scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchRequest {
    pub id: u64,
    /// Prompt (prefill) length in tokens.
    pub prompt_tokens: usize,
    /// Remaining decode steps; requests with zero are not decoded.
    pub remaining: usize,
    /// Higher values are scheduled first.
    pub priority: u8,
    /// Optional latency deadline in milliseconds.
    pub deadline_ms: Option<u64>,
}

/// The plan produced by a [`BatchStrategy`] for one iteration.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BatchDecision {
    /// Waiting request IDs admitted this iteration, in scheduling order.
    pub admitted: Vec<u64>,
    /// `(request id, token count)` prefill work, in execution order.
    pub prefill_chunks: Vec<(u64, usize)>,
    /// Decode batches, each a list of running request IDs.
    pub decode_batches: Vec<Vec<u64>>,
    /// Running request IDs evicted back to the waiting queue.
    pub preempted: Vec<u64>,
}

/// Prompt length at or below which a request counts as "short" for
/// [`BatchStrategy::Selective`].
const SELECTIVE_THRESHOLD: usize = 512;
/// Decode micro-batch size for [`BatchStrategy::MicroBatch`] (and as the
/// interleaving unit of [`BatchStrategy::ChunkedPrefill`]).
const MICRO_BATCH_SIZE: usize = 8;
/// Number of stand-in prefix groups (`id % 8`) for speculative assist.
const PREFIX_GROUPS: u64 = 8;
/// Beam slots allocated per request by [`BatchStrategy::BeamParallel`].
const BEAM_WIDTH: usize = 2;
/// Maximum prefill tokens consumed in one chunked-prefill iteration.
const CHUNKED_PREFILL_CAP: usize = 512;
/// Size of an individual prefill chunk in chunked-prefill mode.
const PREFILL_CHUNK_SIZE: usize = 256;
/// A deadline at or below this value is considered "near" for static batching.
const DEADLINE_NEAR_MS: u64 = 16;

// --- deterministic ordering -------------------------------------------------

/// Order by `(priority desc, id asc)`.
fn order_key(r: &BatchRequest) -> (u8, u64) {
    (r.priority, r.id)
}

fn sorted<'a>(items: &[&'a BatchRequest]) -> Vec<&'a BatchRequest> {
    let mut v: Vec<&BatchRequest> = items.to_vec();
    v.sort_by(|a, b| {
        let (pa, ia) = order_key(a);
        let (pb, ib) = order_key(b);
        pb.cmp(&pa).then(ia.cmp(&ib))
    });
    v
}

/// IDs of running requests that still have decode steps left.
fn decode_ids(reqs: &[&BatchRequest]) -> Vec<u64> {
    reqs.iter()
        .filter(|r| r.remaining > 0)
        .map(|r| r.id)
        .collect()
}

/// Split `ids` into decode batches of at most `group` requests while spending
/// one token per decoded request. Returns the batches and the token count used.
fn decode_batches(ids: &[u64], mut budget: usize, group: usize) -> (Vec<Vec<u64>>, usize) {
    let group = group.max(1);
    let mut out = Vec::new();
    let mut used = 0usize;
    for chunk in ids.chunks(group) {
        if budget == 0 {
            break;
        }
        let take = chunk.len().min(budget);
        if take == 0 {
            break;
        }
        out.push(chunk[..take].to_vec());
        budget -= take;
        used += take;
    }
    (out, used)
}

/// Admit requests with a single full-prefill chunk each, stopping at the first
/// request that cannot fit. Returns admitted IDs, prefill chunks and tokens used.
fn admit_full(
    reqs: &[&BatchRequest],
    mut slots: usize,
    mut budget: usize,
) -> (Vec<u64>, Vec<(u64, usize)>, usize) {
    let mut admitted = Vec::new();
    let mut chunks = Vec::new();
    let mut used = 0usize;
    for r in reqs {
        if slots == 0 || budget == 0 || r.prompt_tokens > budget {
            break;
        }
        admitted.push(r.id);
        slots -= 1;
        if r.prompt_tokens > 0 {
            chunks.push((r.id, r.prompt_tokens));
            used += r.prompt_tokens;
            budget -= r.prompt_tokens;
        }
    }
    (admitted, chunks, used)
}

/// Admit requests whose prefill is split into chunks of at most `chunk`, with
/// total prefill capped at `prefill_cap` (also bounded by `budget`).
fn admit_chunked(
    reqs: &[&BatchRequest],
    mut slots: usize,
    budget: usize,
    prefill_cap: usize,
    chunk: usize,
) -> (Vec<u64>, Vec<(u64, usize)>, usize) {
    let mut cap = budget.min(prefill_cap);
    let chunk = chunk.max(1);
    let mut admitted = Vec::new();
    let mut chunks = Vec::new();
    for r in reqs {
        if slots == 0 || cap == 0 {
            break;
        }
        admitted.push(r.id);
        slots -= 1;
        let mut left = r.prompt_tokens.min(cap);
        while left > 0 {
            let n = left.min(chunk).min(cap);
            if n == 0 {
                break;
            }
            chunks.push((r.id, n));
            cap -= n;
            left -= n;
        }
    }
    (admitted, chunks, budget - cap)
}

// --- strategies -------------------------------------------------------------

fn plan_static(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let mut d = BatchDecision::default();
    let free = max_batch.saturating_sub(running.len());
    let full_group = waiting.len() >= free;
    let deadline_near = waiting.iter().any(|r| {
        r.deadline_ms
            .map(|ms| ms <= DEADLINE_NEAR_MS)
            .unwrap_or(false)
    });

    let mut prefill_used = 0usize;
    if free > 0 && (full_group || deadline_near) {
        let (admitted, chunks, used) = admit_full(waiting, free, token_budget);
        d.admitted = admitted;
        d.prefill_chunks = chunks;
        prefill_used = used;
    }
    let (batches, _) = decode_batches(
        &decode_ids(running),
        token_budget.saturating_sub(prefill_used),
        usize::MAX,
    );
    d.decode_batches = batches;
    d
}

fn plan_continuous(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let free = max_batch.saturating_sub(running.len());
    let (admitted, chunks, used) =
        admit_chunked(waiting, free, token_budget, usize::MAX, usize::MAX);
    let (batches, _) = decode_batches(
        &decode_ids(running),
        token_budget.saturating_sub(used),
        usize::MAX,
    );
    BatchDecision {
        admitted,
        prefill_chunks: chunks,
        decode_batches: batches,
        preempted: Vec::new(),
    }
}

fn plan_chunked_prefill(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let free = max_batch.saturating_sub(running.len());
    // Decode is scheduled first so a long prefill can never starve token
    // generation; its micro-batches are granted a protected slice of budget.
    let decode_reserve = token_budget.min(running.len().max(1));
    let (batches, decode_used) =
        decode_batches(&decode_ids(running), decode_reserve, MICRO_BATCH_SIZE);
    let (admitted, chunks, _) = admit_chunked(
        waiting,
        free,
        token_budget.saturating_sub(decode_used),
        CHUNKED_PREFILL_CAP,
        PREFILL_CHUNK_SIZE,
    );
    BatchDecision {
        admitted,
        prefill_chunks: chunks,
        decode_batches: batches,
        preempted: Vec::new(),
    }
}

fn plan_iteration_level(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let mut d = BatchDecision::default();

    // Decode is one token per active request. If there are more running
    // requests than the budget allows, evict the lowest-priority (then newest)
    // requests until the active set fits exactly.
    let mut active: Vec<&BatchRequest> = running.to_vec();
    let mut victims: Vec<&BatchRequest> = Vec::new();
    while active.len() > token_budget {
        let victim = active
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.priority.cmp(&b.priority).then_with(|| b.id.cmp(&a.id)))
            .map(|(i, _)| i)
            .expect("non-empty active set");
        victims.push(active.remove(victim));
    }
    victims.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)));
    d.preempted = victims.iter().map(|r| r.id).collect();

    let active_decode_ids: Vec<u64> = active
        .iter()
        .filter(|r| r.remaining > 0)
        .map(|r| r.id)
        .collect();
    let (batches, decode_used) = decode_batches(&active_decode_ids, token_budget, usize::MAX);
    d.decode_batches = batches;

    // Admission consumes the exact remaining budget, even if that means a
    // partial final prefill chunk.
    let mut slots = max_batch.saturating_sub(active.len());
    let mut remaining = token_budget.saturating_sub(decode_used);
    for r in waiting {
        if slots == 0 || remaining == 0 {
            break;
        }
        d.admitted.push(r.id);
        slots -= 1;
        let n = r.prompt_tokens.min(remaining);
        if n > 0 {
            d.prefill_chunks.push((r.id, n));
            remaining -= n;
        }
    }
    d
}

fn plan_selective(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let free = max_batch.saturating_sub(running.len());
    let (short, long): (Vec<&BatchRequest>, Vec<&BatchRequest>) = waiting
        .iter()
        .copied()
        .partition(|r| r.prompt_tokens <= SELECTIVE_THRESHOLD);

    let (mut admitted, mut chunks, mut used) = admit_full(&short, free, token_budget);

    // At most one long request gets a slot per tick.
    if admitted.len() < free {
        if let Some(long_req) = long.first() {
            let budget = token_budget.saturating_sub(used);
            if budget > 0 {
                admitted.push(long_req.id);
                let n = long_req.prompt_tokens.min(budget);
                if n > 0 {
                    chunks.push((long_req.id, n));
                    used += n;
                }
            }
        }
    }

    let (batches, _) = decode_batches(
        &decode_ids(running),
        token_budget.saturating_sub(used),
        usize::MAX,
    );
    BatchDecision {
        admitted,
        prefill_chunks: chunks,
        decode_batches: batches,
        preempted: Vec::new(),
    }
}

fn plan_micro_batch(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let free = max_batch.saturating_sub(running.len());
    let (admitted, chunks, used) =
        admit_chunked(waiting, free, token_budget, usize::MAX, usize::MAX);
    let (batches, _) = decode_batches(
        &decode_ids(running),
        token_budget.saturating_sub(used),
        MICRO_BATCH_SIZE,
    );
    BatchDecision {
        admitted,
        prefill_chunks: chunks,
        decode_batches: batches,
        preempted: Vec::new(),
    }
}

fn plan_speculative(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let mut d = BatchDecision::default();

    // Group waiting requests by a stand-in prefix hash. Within each group the
    // highest-priority request is the leader whose prompt is prefilled once;
    // followers share that verification pass and cost no prefill tokens.
    let mut groups: Vec<(u64, Vec<&BatchRequest>)> = Vec::new();
    for r in waiting {
        let key = r.id % PREFIX_GROUPS;
        if let Some((_, members)) = groups.iter_mut().find(|(k, _)| *k == key) {
            members.push(r);
        } else {
            groups.push((key, vec![r]));
        }
    }
    fn leader<'a>(members: &[&'a BatchRequest]) -> &'a BatchRequest {
        members
            .iter()
            .copied()
            .min_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)))
            .expect("non-empty prefix group")
    }
    groups.sort_by(|a, b| {
        let (pa, ia) = order_key(leader(&a.1));
        let (pb, ib) = order_key(leader(&b.1));
        pb.cmp(&pa).then(ia.cmp(&ib)).then(a.0.cmp(&b.0))
    });

    let mut slots = max_batch.saturating_sub(running.len());
    let mut budget = token_budget;
    for (_, members) in &groups {
        if slots == 0 || budget == 0 {
            break;
        }
        for r in members {
            if slots == 0 {
                break;
            }
            d.admitted.push(r.id);
            slots -= 1;
        }
        let lead = leader(members);
        let n = lead.prompt_tokens.min(budget);
        if n > 0 {
            d.prefill_chunks.push((lead.id, n));
            budget -= n;
        }
    }

    // Running requests are decoded in prefix groups so verification can be
    // shared across each group.
    let mut grouped: Vec<(u64, Vec<u64>)> = Vec::new();
    for r in decode_ids(running) {
        let key = r % PREFIX_GROUPS;
        if let Some((_, v)) = grouped.iter_mut().find(|(k, _)| *k == key) {
            v.push(r);
        } else {
            grouped.push((key, vec![r]));
        }
    }
    grouped.sort_by_key(|(k, _)| *k);
    let mut rem = budget;
    for (_, ids) in grouped {
        if rem == 0 {
            break;
        }
        let take = ids.len().min(rem);
        d.decode_batches.push(ids[..take].to_vec());
        rem -= take;
    }
    d
}

fn plan_beam_parallel(
    waiting: &[&BatchRequest],
    running: &[&BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> BatchDecision {
    let mut d = BatchDecision::default();
    let mut slots = max_batch.saturating_sub(running.len());
    let mut budget = token_budget;

    for r in waiting {
        if slots < BEAM_WIDTH {
            break;
        }
        let cost = r.prompt_tokens.saturating_mul(BEAM_WIDTH);
        if cost > budget {
            break;
        }
        d.admitted.push(r.id);
        slots -= BEAM_WIDTH;
        // One prefill per beam slot: the request is multiplied BEAM_WIDTH ways.
        for _ in 0..BEAM_WIDTH {
            let n = r.prompt_tokens.min(budget);
            if n > 0 {
                d.prefill_chunks.push((r.id, n));
                budget -= n;
            }
        }
    }

    // Expand each running request into its beam slots for decode.
    let mut expanded = Vec::new();
    for r in running {
        if r.remaining == 0 {
            continue;
        }
        for _ in 0..BEAM_WIDTH {
            expanded.push(r.id);
        }
    }
    let (batches, _) = decode_batches(&expanded, budget, max_batch);
    d.decode_batches = batches;
    d
}

// --- public API -------------------------------------------------------------

/// Build the deterministic batching decision for one scheduler iteration.
///
/// Returns an error if `max_batch` or `token_budget` is zero.
pub fn plan_batch(
    strategy: BatchStrategy,
    waiting: &[BatchRequest],
    running: &[BatchRequest],
    max_batch: usize,
    token_budget: usize,
) -> Result<BatchDecision> {
    if max_batch == 0 {
        bail!("max_batch must be greater than zero");
    }
    if token_budget == 0 {
        bail!("token_budget must be greater than zero");
    }

    let w: Vec<&BatchRequest> = waiting.iter().collect();
    let r: Vec<&BatchRequest> = running.iter().collect();
    let w = sorted(&w);
    let r = sorted(&r);

    Ok(match strategy {
        BatchStrategy::Static => plan_static(&w, &r, max_batch, token_budget),
        BatchStrategy::Continuous => plan_continuous(&w, &r, max_batch, token_budget),
        BatchStrategy::ChunkedPrefill => plan_chunked_prefill(&w, &r, max_batch, token_budget),
        BatchStrategy::IterationLevel => plan_iteration_level(&w, &r, max_batch, token_budget),
        BatchStrategy::Selective => plan_selective(&w, &r, max_batch, token_budget),
        BatchStrategy::MicroBatch => plan_micro_batch(&w, &r, max_batch, token_budget),
        BatchStrategy::SpeculativeAssist => plan_speculative(&w, &r, max_batch, token_budget),
        BatchStrategy::BeamParallel => plan_beam_parallel(&w, &r, max_batch, token_budget),
    })
}

/// Parse a strategy name (case-insensitive; `-` and spaces are accepted in
/// place of `_`).
pub fn strategy_from_str(s: &str) -> Result<BatchStrategy> {
    let norm = s
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .replace(' ', "_");
    match norm.as_str() {
        "static" => Ok(BatchStrategy::Static),
        "continuous" => Ok(BatchStrategy::Continuous),
        "chunked_prefill" | "chunked" => Ok(BatchStrategy::ChunkedPrefill),
        "iteration_level" | "iteration" => Ok(BatchStrategy::IterationLevel),
        "selective" => Ok(BatchStrategy::Selective),
        "micro_batch" | "microbatch" => Ok(BatchStrategy::MicroBatch),
        "speculative_assist" | "speculative" => Ok(BatchStrategy::SpeculativeAssist),
        "beam_parallel" | "beam" => Ok(BatchStrategy::BeamParallel),
        _ => Err(anyhow!("unknown batch strategy: {s}")),
    }
}

/// A short human-readable description of a strategy.
pub fn describe(strategy: BatchStrategy) -> &'static str {
    match strategy {
        BatchStrategy::Static => {
            "Static batching: launch a batch only once a full group is ready (or a deadline is near)."
        }
        BatchStrategy::Continuous => {
            "Continuous batching: admit as slots free and decode all running requests together."
        }
        BatchStrategy::ChunkedPrefill => {
            "Chunked prefill: cap prefill tokens per iteration and interleave decode micro-batches."
        }
        BatchStrategy::IterationLevel => {
            "Iteration-level batching: spend the exact token budget and preempt lowest-priority requests when over."
        }
        BatchStrategy::Selective => {
            "Selective batching: admit short prompts plus one long prompt per tick."
        }
        BatchStrategy::MicroBatch => {
            "Micro-batch decode: split running requests into fixed-size decode micro-batches."
        }
        BatchStrategy::SpeculativeAssist => {
            "Speculative assist: group requests by prefix hash for shared verification."
        }
        BatchStrategy::BeamParallel => {
            "Beam-parallel batching: expand each request into beam slots within the batch limit."
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(id: u64, prompt_tokens: usize, remaining: usize, priority: u8) -> BatchRequest {
        BatchRequest {
            id,
            prompt_tokens,
            remaining,
            priority,
            deadline_ms: None,
        }
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        assert!(plan_batch(BatchStrategy::Static, &[], &[], 0, 10).is_err());
        assert!(plan_batch(BatchStrategy::Continuous, &[], &[], 4, 0).is_err());
        assert!(plan_batch(BatchStrategy::BeamParallel, &[], &[], 0, 0).is_err());
        for s in [
            BatchStrategy::Static,
            BatchStrategy::Continuous,
            BatchStrategy::ChunkedPrefill,
            BatchStrategy::IterationLevel,
            BatchStrategy::Selective,
            BatchStrategy::MicroBatch,
            BatchStrategy::SpeculativeAssist,
            BatchStrategy::BeamParallel,
        ] {
            assert!(plan_batch(s, &[], &[], 0, 1).is_err());
            assert!(plan_batch(s, &[], &[], 1, 0).is_err());
        }
    }

    #[test]
    fn priority_ordering_is_by_priority_desc_then_id_asc() {
        let waiting = [req(3, 10, 1, 1), req(1, 10, 1, 9), req(2, 10, 1, 5)];
        let d = plan_batch(BatchStrategy::Continuous, &waiting, &[], 3, 1000).unwrap();
        assert_eq!(d.admitted, vec![1, 2, 3]);
        assert_eq!(d.prefill_chunks, vec![(1, 10), (2, 10), (3, 10)]);
    }

    #[test]
    fn static_waits_for_a_full_group_or_deadline() {
        let partial = [req(1, 10, 1, 1), req(2, 10, 1, 1)];
        let d = plan_batch(BatchStrategy::Static, &partial, &[], 4, 1000).unwrap();
        assert!(d.admitted.is_empty());
        assert!(d.prefill_chunks.is_empty());

        let full = [
            req(1, 10, 1, 1),
            req(2, 10, 1, 1),
            req(3, 10, 1, 1),
            req(4, 10, 1, 1),
        ];
        let d = plan_batch(BatchStrategy::Static, &full, &[], 4, 1000).unwrap();
        assert_eq!(d.admitted, vec![1, 2, 3, 4]);

        let mut urgent = req(9, 10, 1, 9);
        urgent.deadline_ms = Some(1);
        let with_urgent = [req(1, 10, 1, 1), urgent];
        let d = plan_batch(BatchStrategy::Static, &with_urgent, &[], 4, 1000).unwrap();
        assert_eq!(d.admitted, vec![9, 1]);

        // A distant deadline does not count as "near".
        let mut not_urgent = req(9, 10, 1, 9);
        not_urgent.deadline_ms = Some(5_000);
        let with_far = [req(1, 10, 1, 1), not_urgent];
        let d = plan_batch(BatchStrategy::Static, &with_far, &[], 4, 1000).unwrap();
        assert!(d.admitted.is_empty());
    }

    #[test]
    fn continuous_admits_as_slots_free_and_decodes_all_running() {
        let running = [req(100, 50, 2, 1)];
        let waiting = [req(1, 10, 1, 5), req(2, 10, 1, 3), req(3, 10, 1, 7)];
        let d = plan_batch(BatchStrategy::Continuous, &waiting, &running, 2, 1000).unwrap();
        assert_eq!(d.admitted, vec![3]);
        assert_eq!(d.prefill_chunks, vec![(3, 10)]);
        assert_eq!(d.decode_batches, vec![vec![100]]);
        assert!(d.preempted.is_empty());
    }

    #[test]
    fn chunked_prefill_caps_prefill_and_interleaves_decode() {
        let waiting = [req(1, 600, 1, 1)];
        let d = plan_batch(BatchStrategy::ChunkedPrefill, &waiting, &[], 4, 1000).unwrap();
        let sum: usize = d.prefill_chunks.iter().map(|(_, n)| *n).sum();
        assert_eq!(sum, CHUNKED_PREFILL_CAP);
        assert_eq!(d.prefill_chunks, vec![(1, 256), (1, 256)]);

        let running: Vec<BatchRequest> = (101..=110).map(|id| req(id, 10, 1, 1)).collect();
        let d = plan_batch(BatchStrategy::ChunkedPrefill, &waiting, &running, 32, 1000).unwrap();
        let prefill: usize = d.prefill_chunks.iter().map(|(_, n)| *n).sum();
        let decode: usize = d.decode_batches.iter().map(|b| b.len()).sum();
        assert!(prefill + decode <= 1000);
        assert_eq!(
            d.decode_batches.iter().map(|b| b.len()).collect::<Vec<_>>(),
            vec![8, 2]
        );
    }

    #[test]
    fn iteration_level_preempts_lowest_priority_when_over_budget() {
        let running = [req(1, 10, 1, 9), req(2, 10, 1, 1), req(3, 10, 1, 5)];
        let d = plan_batch(BatchStrategy::IterationLevel, &[], &running, 16, 2).unwrap();
        assert_eq!(d.preempted, vec![2]);
        assert_eq!(d.decode_batches, vec![vec![1, 3]]);

        // Ties on priority evict the newest (highest id) request.
        let tied = [req(5, 10, 1, 1), req(2, 10, 1, 1)];
        let d = plan_batch(BatchStrategy::IterationLevel, &[], &tied, 16, 1).unwrap();
        assert_eq!(d.preempted, vec![5]);
        assert_eq!(d.decode_batches, vec![vec![2]]);
    }

    #[test]
    fn iteration_level_uses_the_exact_budget() {
        let running = [req(100, 10, 1, 1)];
        let waiting = [req(1, 7, 1, 2), req(2, 20, 1, 1)];
        let d = plan_batch(BatchStrategy::IterationLevel, &waiting, &running, 8, 16).unwrap();
        let prefill: usize = d.prefill_chunks.iter().map(|(_, n)| *n).sum();
        let decode: usize = d.decode_batches.iter().map(|b| b.len()).sum();
        assert_eq!(prefill + decode, 16);
        // The second waiting request receives the partial remainder.
        assert_eq!(d.prefill_chunks, vec![(1, 7), (2, 8)]);
    }

    #[test]
    fn selective_admits_short_prompts_plus_one_long() {
        let waiting = [
            req(1, 700, 1, 9),
            req(2, 500, 1, 5),
            req(3, 300, 1, 3),
            req(4, 800, 1, 7),
        ];
        let d = plan_batch(BatchStrategy::Selective, &waiting, &[], 8, 10_000).unwrap();
        assert_eq!(d.admitted, vec![2, 3, 1]);
        assert_eq!(d.prefill_chunks, vec![(2, 500), (3, 300), (1, 700)]);
    }

    #[test]
    fn micro_batch_splits_decode_into_groups_of_eight() {
        let running: Vec<BatchRequest> = (1..=20).map(|id| req(id, 10, 1, 1)).collect();
        let d = plan_batch(BatchStrategy::MicroBatch, &[], &running, 32, 1000).unwrap();
        assert_eq!(
            d.decode_batches.iter().map(|b| b.len()).collect::<Vec<_>>(),
            vec![8, 8, 4]
        );
        assert!(d.decode_batches.iter().flatten().copied().eq(1..=20));
    }

    #[test]
    fn speculative_assist_groups_by_prefix_hash() {
        let waiting = [req(1, 10, 1, 1), req(9, 10, 1, 3), req(2, 10, 1, 5)];
        let d = plan_batch(BatchStrategy::SpeculativeAssist, &waiting, &[], 8, 1000).unwrap();
        // Group id%8==2 (leader 2) outranks group id%8==1 (leader 9).
        assert_eq!(d.admitted, vec![2, 9, 1]);
        // One shared prefill per group leader; follower 1 costs no tokens.
        assert_eq!(d.prefill_chunks, vec![(2, 10), (9, 10)]);
    }

    #[test]
    fn beam_parallel_multiplies_requests_into_beam_slots() {
        let waiting = [req(1, 10, 1, 1), req(2, 10, 1, 2)];
        let running = [req(100, 10, 1, 1)];
        let d = plan_batch(BatchStrategy::BeamParallel, &waiting, &running, 5, 1000).unwrap();
        assert_eq!(d.admitted, vec![2, 1]);
        assert_eq!(d.prefill_chunks, vec![(2, 10), (2, 10), (1, 10), (1, 10)]);
        assert_eq!(d.decode_batches, vec![vec![100, 100]]);

        // Only ceil(free / BEAM_WIDTH) requests fit within max_batch.
        let d = plan_batch(BatchStrategy::BeamParallel, &waiting, &running, 3, 1000).unwrap();
        assert_eq!(d.admitted, vec![2]);
    }

    #[test]
    fn all_strategies_respect_the_token_budget() {
        let waiting = [req(1, 300, 1, 1), req(2, 400, 1, 2), req(3, 250, 1, 3)];
        let running: Vec<BatchRequest> = (100..=104).map(|id| req(id, 10, 1, 1)).collect();
        for s in [
            BatchStrategy::Static,
            BatchStrategy::Continuous,
            BatchStrategy::ChunkedPrefill,
            BatchStrategy::IterationLevel,
            BatchStrategy::Selective,
            BatchStrategy::MicroBatch,
            BatchStrategy::SpeculativeAssist,
            BatchStrategy::BeamParallel,
        ] {
            let d = plan_batch(s, &waiting, &running, 8, 500).unwrap();
            let prefill: usize = d.prefill_chunks.iter().map(|(_, n)| *n).sum();
            let decode: usize = d.decode_batches.iter().map(|b| b.len()).sum();
            assert!(
                prefill + decode <= 500,
                "{s:?} used {} tokens",
                prefill + decode
            );
        }
    }

    #[test]
    fn decisions_are_deterministic() {
        let waiting = [
            req(3, 100, 1, 1),
            req(1, 200, 1, 9),
            req(2, 150, 1, 5),
            req(4, 120, 1, 5),
        ];
        let running = [req(50, 10, 1, 2), req(51, 10, 1, 8)];
        for s in [
            BatchStrategy::Static,
            BatchStrategy::Continuous,
            BatchStrategy::ChunkedPrefill,
            BatchStrategy::IterationLevel,
            BatchStrategy::Selective,
            BatchStrategy::MicroBatch,
            BatchStrategy::SpeculativeAssist,
            BatchStrategy::BeamParallel,
        ] {
            let a = plan_batch(s, &waiting, &running, 4, 600).unwrap();
            let b = plan_batch(s, &waiting, &running, 4, 600).unwrap();
            assert_eq!(a, b, "{s:?} produced a non-deterministic decision");
        }
    }

    #[test]
    fn strategy_from_str_and_describe() {
        assert_eq!(strategy_from_str("static").unwrap(), BatchStrategy::Static);
        assert_eq!(
            strategy_from_str("Chunked-Prefill").unwrap(),
            BatchStrategy::ChunkedPrefill
        );
        assert_eq!(
            strategy_from_str("iteration level").unwrap(),
            BatchStrategy::IterationLevel
        );
        assert_eq!(
            strategy_from_str("microbatch").unwrap(),
            BatchStrategy::MicroBatch
        );
        assert_eq!(
            strategy_from_str("speculative_assist").unwrap(),
            BatchStrategy::SpeculativeAssist
        );
        assert_eq!(
            strategy_from_str("beam").unwrap(),
            BatchStrategy::BeamParallel
        );
        assert!(strategy_from_str("nonsense").is_err());

        for s in [
            BatchStrategy::Static,
            BatchStrategy::Continuous,
            BatchStrategy::ChunkedPrefill,
            BatchStrategy::IterationLevel,
            BatchStrategy::Selective,
            BatchStrategy::MicroBatch,
            BatchStrategy::SpeculativeAssist,
            BatchStrategy::BeamParallel,
        ] {
            assert!(!describe(s).is_empty());
        }
    }
}
