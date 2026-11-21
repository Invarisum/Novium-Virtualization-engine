//! Sparse MoE expert-parallel (EP) dispatch/combine with top-k routing.
//!
//! Experts are sharded contiguously across ranks: an expert `e` lives on
//! `e / experts_per_rank`. For every token the top-k router selects experts
//! and normalized gates. [`dispatch`] groups token vectors by the rank that
//! owns each selected expert; [`combine`] folds the expert outputs back into
//! per-token tensors using those gates.
//!
//! # Rank-local vs. cross-rank execution
//!
//! The pure primitives ([`route`], [`dispatch`], [`combine`]) are transport-free.
//! On their own they only cover the rank-local case: a rank routes its own
//! tokens and computes only the experts it owns, so [`combine`] sees a partial
//! set of results. The helpers in the "cross-rank exchange" section make this
//! genuinely distributed by using the existing RDMA collectives:
//!
//! 1. [`dispatch`] groups token vectors by the rank that owns each expert.
//! 2. [`exchange_payloads`] all-gathers the per-rank payload contributions so
//!    every rank sees the entries meant for every owner.
//! 3. Each rank computes the entries whose experts it owns (see
//!    [`expert_owner`]) and [`exchange_results`] all-gathers those outputs so
//!    every rank holds the full top-k result set.
//! 4. [`combine`] folds the complete set back into per-token tensors.
//!
//! [`distributed_moe`] wires the replicated-token variant behind one compute
//! closure; [`distributed_moe_sharded`] runs the full sequence with two fresh
//! sessions (a `ClusterSession` only supports one collective round).

use crate::engine::experts::top_k_experts;
use anyhow::{anyhow, bail, Result};
use novium_virt_execution::cluster::ClusterSession;
use novium_virt_rdma::collectives::all_gather;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct ExpertParallelConfig {
    pub world_size: usize,
    pub rank: usize,
    pub experts: usize,
    pub experts_per_rank: usize,
    pub top_k: usize,
}

impl ExpertParallelConfig {
    /// Contiguous sharding with ceiling division so every expert has an owner
    /// even when `experts` is not a multiple of `world_size`.
    pub fn new(world_size: usize, rank: usize, experts: usize, top_k: usize) -> Self {
        let experts_per_rank = if world_size == 0 {
            0
        } else {
            experts / world_size + usize::from(experts % world_size != 0)
        };
        Self {
            world_size,
            rank,
            experts,
            experts_per_rank,
            top_k,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.world_size == 0 {
            bail!("expert parallel: world_size must be positive");
        }
        if self.rank >= self.world_size {
            bail!(
                "expert parallel: rank {} out of range for world_size {}",
                self.rank,
                self.world_size
            );
        }
        if self.experts == 0 {
            bail!("expert parallel: experts must be positive");
        }
        if self.top_k == 0 {
            bail!("expert parallel: top_k must be positive");
        }
        if self.top_k > self.experts {
            bail!(
                "expert parallel: top_k {} exceeds experts {}",
                self.top_k,
                self.experts
            );
        }
        if self.experts_per_rank == 0 {
            bail!("expert parallel: experts_per_rank must be positive");
        }
        let capacity = self
            .experts_per_rank
            .checked_mul(self.world_size)
            .ok_or_else(|| anyhow!("expert parallel: shard capacity overflow"))?;
        if capacity < self.experts {
            bail!(
                "expert parallel: experts_per_rank {} * world_size {} cannot cover {} experts",
                self.experts_per_rank,
                self.world_size,
                self.experts
            );
        }
        Ok(())
    }
}

/// Owning rank of an expert under contiguous sharding.
///
/// A degenerate config (`experts_per_rank == 0`) maps everything to rank 0
/// rather than panicking; callers should `validate()` first.
pub fn expert_owner(expert: usize, cfg: &ExpertParallelConfig) -> usize {
    if cfg.experts_per_rank == 0 {
        0
    } else {
        expert / cfg.experts_per_rank
    }
}

/// Route every token to its top-k experts with softmax-normalized gate
/// weights. `router_logits` is a flat `[tokens, experts]` buffer.
pub fn route(router_logits: &[f32], cfg: &ExpertParallelConfig) -> Result<Vec<Vec<(usize, f32)>>> {
    cfg.validate()?;
    if router_logits.is_empty() {
        return Ok(Vec::new());
    }
    if router_logits.len() % cfg.experts != 0 {
        bail!(
            "route: router_logits length {} not divisible by experts {}",
            router_logits.len(),
            cfg.experts
        );
    }
    let tokens = router_logits.len() / cfg.experts;
    let mut routes = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let logits = &router_logits[t * cfg.experts..(t + 1) * cfg.experts];
        routes.push(top_k_experts(logits, cfg.top_k));
    }
    Ok(routes)
}

/// Build per-destination-rank payloads of `(token_index, expert_id, token_vector)`.
/// The gate weight is intentionally left out: each rank recomputes it from
/// `routes` during [`combine`].
pub fn dispatch(
    tokens: &[Vec<f32>],
    routes: &[Vec<(usize, f32)>],
    cfg: &ExpertParallelConfig,
) -> Result<Vec<Vec<(usize, usize, Vec<f32>)>>> {
    cfg.validate()?;
    if tokens.len() != routes.len() {
        bail!(
            "dispatch: {} tokens but {} route rows",
            tokens.len(),
            routes.len()
        );
    }
    let mut payloads: Vec<Vec<(usize, usize, Vec<f32>)>> =
        (0..cfg.world_size).map(|_| Vec::new()).collect();
    for (t, token) in tokens.iter().enumerate() {
        for &(expert, _weight) in &routes[t] {
            if expert >= cfg.experts {
                bail!(
                    "dispatch: expert {} out of range (experts {})",
                    expert,
                    cfg.experts
                );
            }
            let owner = expert_owner(expert, cfg);
            if owner >= cfg.world_size {
                bail!(
                    "dispatch: expert {} maps to owner {} outside world_size {}",
                    expert,
                    owner,
                    cfg.world_size
                );
            }
            payloads[owner].push((t, expert, token.clone()));
        }
    }
    Ok(payloads)
}

/// Weighted-sum local expert outputs back into `[tokens, dim]` tensors.
/// A routed expert with no matching result contributes zero (and so do
/// non-routed experts), which makes partial/failed results safe to combine.
pub fn combine(
    local_results: &[(usize, usize, Vec<f32>)],
    routes: &[Vec<(usize, f32)>],
    cfg: &ExpertParallelConfig,
    dim: usize,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    if dim == 0 {
        bail!("combine: dim must be positive");
    }
    let tokens = routes.len();
    let len = tokens
        .checked_mul(dim)
        .ok_or_else(|| anyhow!("combine: output size overflow"))?;
    let mut out = vec![0.0f32; len];
    for (token_index, expert_id, result) in local_results {
        if *token_index >= tokens {
            bail!(
                "combine: token index {} out of range ({} tokens)",
                token_index,
                tokens
            );
        }
        if *expert_id >= cfg.experts {
            bail!(
                "combine: expert {} out of range (experts {})",
                expert_id,
                cfg.experts
            );
        }
        if result.len() != dim {
            bail!(
                "combine: result for token {} expert {} has len {}, expected {}",
                token_index,
                expert_id,
                result.len(),
                dim
            );
        }
        let weight = routes[*token_index]
            .iter()
            .find(|(e, _)| e == expert_id)
            .map(|(_, w)| *w)
            .unwrap_or(0.0);
        if weight == 0.0 {
            continue;
        }
        let base = *token_index * dim;
        for i in 0..dim {
            out[base + i] += weight * result[i];
        }
    }
    Ok(out)
}

/// Load counters over per-rank dispatch payloads. `dispatched`/`received`
/// count token-expert assignments on the send/receive side of the exchange;
/// `max_tokens_per_rank` is the busiest rank's payload size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertParallelStats {
    pub dispatched: u64,
    pub received: u64,
    pub max_tokens_per_rank: usize,
}

pub fn stats(payloads: &[Vec<(usize, usize, Vec<f32>)>]) -> ExpertParallelStats {
    let mut dispatched = 0u64;
    let mut max_tokens_per_rank = 0usize;
    for payload in payloads {
        dispatched = dispatched.saturating_add(payload.len() as u64);
        max_tokens_per_rank = max_tokens_per_rank.max(payload.len());
    }
    ExpertParallelStats {
        dispatched,
        received: dispatched,
        max_tokens_per_rank,
    }
}

// ---------------------------------------------------------------------------
// Cross-rank exchange
// ---------------------------------------------------------------------------
//
// `all_gather` transports `&[f32]` only and concatenates the per-rank
// contributions in rank order. Integers (token index, expert id, vector length,
// entry count) are therefore stored as exact `u32 -> f32` bit patterns via
// `f32::from_bits`/`f32::to_bits`. The transport copies raw bytes (no float
// arithmetic), so the bits round-trip exactly on every peer.
//
// Contribution layout (one per rank):
//
//     [count: u32 bits, (token: u32, expert: u32, len: u32, f32[len]) ; count]
//
// The leading count is what lets [`decode_gathered`] recover rank boundaries
// from the concatenated buffer without any out-of-band metadata.

#[inline]
fn word_for_u32(value: usize) -> Result<f32> {
    let narrowed = u32::try_from(value)
        .map_err(|_| anyhow!("expert parallel: value {} does not fit in u32", value))?;
    Ok(f32::from_bits(narrowed))
}

#[inline]
fn u32_from_word(word: f32) -> u32 {
    word.to_bits()
}

/// Serialize one rank's `(token, expert, vector)` entries into the flat f32
/// buffer consumed by [`all_gather`]. See the module section above for the exact
/// layout. Pure helper: no network and no `ClusterSession` required.
pub fn serialize_entries(entries: &[(usize, usize, Vec<f32>)]) -> Result<Vec<f32>> {
    let count = word_for_u32(entries.len())?;
    let words = entries.iter().try_fold(1usize, |acc, (_, _, vec)| {
        acc.checked_add(3)
            .and_then(|n| n.checked_add(vec.len()))
            .ok_or_else(|| anyhow!("expert parallel: serialized payload size overflow"))
    })?;
    let mut out = Vec::with_capacity(words);
    out.push(count);
    for (token, expert, vec) in entries {
        out.push(word_for_u32(*token)?);
        out.push(word_for_u32(*expert)?);
        out.push(word_for_u32(vec.len())?);
        out.extend_from_slice(vec);
    }
    Ok(out)
}

fn take_word<'a>(buf: &'a [f32], pos: &mut usize, what: &str) -> Result<f32> {
    let word = buf
        .get(*pos)
        .copied()
        .ok_or_else(|| anyhow!("expert parallel: truncated buffer while reading {}", what))?;
    *pos += 1;
    Ok(word)
}

fn take_slice<'a>(buf: &'a [f32], pos: &mut usize, len: usize, what: &str) -> Result<&'a [f32]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| anyhow!("expert parallel: {} length overflow", what))?;
    let slice = buf
        .get(*pos..end)
        .ok_or_else(|| anyhow!("expert parallel: truncated buffer while reading {}", what))?;
    *pos = end;
    Ok(slice)
}

/// Decode a buffer produced by concatenating `ranks` [`serialize_entries`]
/// contributions (i.e. the result of [`all_gather`]) back into per-rank slices.
///
/// Returns one `Vec` per contributing rank, in rank order. Every length/count
/// field is bounds-checked and the buffer must be consumed exactly; malformed
/// or trailing data is rejected rather than silently ignored. Pure helper.
pub fn decode_gathered(buf: &[f32], ranks: usize) -> Result<Vec<Vec<(usize, usize, Vec<f32>)>>> {
    let mut out = Vec::with_capacity(ranks);
    let mut pos = 0usize;
    for _ in 0..ranks {
        let count = u32_from_word(take_word(buf, &mut pos, "entry count")?) as usize;
        // Bound the initial allocation; the loop below still validates every
        // individual length before reading it.
        let mut chunk = Vec::with_capacity(count.min(1024));
        for _ in 0..count {
            let token = u32_from_word(take_word(buf, &mut pos, "token index")?) as usize;
            let expert = u32_from_word(take_word(buf, &mut pos, "expert id")?) as usize;
            let len = u32_from_word(take_word(buf, &mut pos, "vector length")?) as usize;
            let data = take_slice(buf, &mut pos, len, "token vector")?;
            chunk.push((token, expert, data.to_vec()));
        }
        out.push(chunk);
    }
    if pos != buf.len() {
        bail!(
            "expert parallel: gathered buffer has {} trailing words after {} ranks",
            buf.len() - pos,
            ranks
        );
    }
    Ok(out)
}

/// Borrow the payload contribution belonging to `rank` from a per-rank payload
/// table. Out-of-range ranks yield an empty slice instead of panicking.
pub fn local_slice(
    payloads: &[Vec<(usize, usize, Vec<f32>)>],
    rank: usize,
) -> &[(usize, usize, Vec<f32>)] {
    payloads.get(rank).map(Vec::as_slice).unwrap_or(&[])
}

/// All-gather the per-rank payload contributions across the cluster.
///
/// `payloads` is indexed by rank (as produced by [`dispatch`]). This rank
/// contributes `payloads[session.config.rank]` via `all_gather`; the gathered
/// concatenation is decoded back into `Vec`s indexed by the contributing rank.
/// With a single peer the collectives are an identity operation, so no server
/// is contacted and a clone of `payloads` is returned.
///
/// Deterministic: ranks appear in ascending order and entries keep their local
/// order within each rank. Every header/length is bounds-checked.
pub fn exchange_payloads(
    payloads: &[Vec<(usize, usize, Vec<f32>)>],
    session: &ClusterSession,
) -> Result<Vec<Vec<(usize, usize, Vec<f32>)>>> {
    let peers = &session.config.peers;
    let rank = session.config.rank;
    if rank >= peers.len() {
        bail!(
            "expert parallel: rank {} out of range for {} peers",
            rank,
            peers.len()
        );
    }
    if peers.len() <= 1 {
        // Matches `ClusterSession::start`: no server is mounted for <= 1 peers.
        return Ok(payloads.to_vec());
    }
    if payloads.len() != peers.len() {
        bail!(
            "expert parallel: {} payload ranks but {} peers",
            payloads.len(),
            peers.len()
        );
    }
    let local = serialize_entries(local_slice(payloads, rank))?;
    let gathered = all_gather(peers, rank, &local)?;
    decode_gathered(&gathered, peers.len())
}

/// Variant of [`exchange_payloads`] that regroups the gathered entries by the
/// rank that actually owns each expert (via [`expert_owner`]), rather than by
/// the rank that contributed them.
///
/// The plain `exchange_payloads` signature cannot do this on its own because it
/// receives no `ExpertParallelConfig`; this helper takes the config explicitly.
/// Use it when contributions are not already owner-grouped (e.g. sharded
/// tokens, where each rank contributes a flat dispatch of all its entries).
pub fn exchange_payloads_by_owner(
    payloads: &[Vec<(usize, usize, Vec<f32>)>],
    cfg: &ExpertParallelConfig,
    session: &ClusterSession,
) -> Result<Vec<Vec<(usize, usize, Vec<f32>)>>> {
    cfg.validate()?;
    let gathered = exchange_payloads(payloads, session)?;
    let mut by_owner: Vec<Vec<(usize, usize, Vec<f32>)>> =
        (0..cfg.world_size).map(|_| Vec::new()).collect();
    for chunk in gathered {
        for entry in chunk {
            let owner = expert_owner(entry.1, cfg);
            if owner >= by_owner.len() {
                bail!(
                    "expert parallel: expert {} maps to owner {} outside world_size {}",
                    entry.1,
                    owner,
                    cfg.world_size
                );
            }
            by_owner[owner].push(entry);
        }
    }
    Ok(by_owner)
}

/// Keep the first result for each `(token, expert)` pair, preserving rank order
/// and then local order. Used to collapse duplicate contributions after a
/// gather (replicated tokens or repeated compute produce identical outputs).
fn dedupe_results<I>(entries: I) -> Vec<(usize, usize, Vec<f32>)>
where
    I: IntoIterator<Item = (usize, usize, Vec<f32>)>,
{
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for entry in entries {
        if seen.insert((entry.0, entry.1)) {
            out.push(entry);
        }
    }
    out
}

/// All-gather the `(token, expert, vector)` results from every rank so that
/// each rank ends up with all experts' outputs, then dedupe by `(token, expert)`.
///
/// With a single peer this only performs the local dedupe (no network). Results
/// are ordered by contributing rank and then by their original local order;
/// duplicates keep the first occurrence.
pub fn exchange_results(
    results: &[(usize, usize, Vec<f32>)],
    session: &ClusterSession,
) -> Result<Vec<(usize, usize, Vec<f32>)>> {
    let peers = &session.config.peers;
    let rank = session.config.rank;
    if rank >= peers.len() {
        bail!(
            "expert parallel: rank {} out of range for {} peers",
            rank,
            peers.len()
        );
    }
    if peers.len() <= 1 {
        return Ok(dedupe_results(results.iter().cloned()));
    }
    let local = serialize_entries(results)?;
    let gathered = all_gather(peers, rank, &local)?;
    let chunks = decode_gathered(&gathered, peers.len())?;
    Ok(dedupe_results(chunks.into_iter().flatten()))
}

/// Validate shared MoE inputs and return `(routes, dim)`.
fn moe_setup(
    inputs: &[Vec<f32>],
    router_logits: &[f32],
    cfg: &ExpertParallelConfig,
) -> Result<(Vec<Vec<(usize, f32)>>, usize)> {
    cfg.validate()?;
    if inputs.is_empty() || router_logits.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let dim = inputs[0].len();
    if dim == 0 {
        bail!("distributed_moe: token dimension must be positive");
    }
    if inputs.iter().any(|token| token.len() != dim) {
        bail!("distributed_moe: tokens must all have dimension {}", dim);
    }
    let routes = route(router_logits, cfg)?;
    if routes.len() != inputs.len() {
        bail!(
            "distributed_moe: {} tokens but {} route rows",
            inputs.len(),
            routes.len()
        );
    }
    Ok((routes, dim))
}

/// Run the `compute` closure for the entries in `entries` whose expert is owned
/// by `rank`, skipping duplicate `(token, expert)` pairs. Shared by the two
/// `distributed_moe` variants.
fn compute_owned<F>(
    entries: &[Vec<(usize, usize, Vec<f32>)>],
    cfg: &ExpertParallelConfig,
    rank: usize,
    dim: usize,
    compute: &F,
) -> Result<Vec<(usize, usize, Vec<f32>)>>
where
    F: Fn(usize, usize, &[f32]) -> Result<Vec<f32>>,
{
    let mut seen = HashSet::new();
    let mut results = Vec::new();
    for chunk in entries {
        for &(token, expert, ref vec) in chunk {
            if expert_owner(expert, cfg) != rank || !seen.insert((token, expert)) {
                continue;
            }
            let out = compute(expert, token, vec)?;
            if out.len() != dim {
                bail!(
                    "distributed_moe: expert {} returned len {}, expected {}",
                    expert,
                    out.len(),
                    dim
                );
            }
            results.push((token, expert, out));
        }
    }
    Ok(results)
}

/// End-to-end cross-rank sparse MoE for the **replicated-token** case (the
/// common case, and the one used by `engine::moe_ffn`).
///
/// The `compute` closure is called as `compute(expert_id, token_index,
/// token_vector)` for every locally owned entry and must return that expert's
/// output vector of length `dim` (matching `inputs[0]`).
///
/// Every rank sees the same tokens/routes, dispatches locally, computes only
/// the experts it owns, and then performs **one** [`exchange_results`] round so
/// each rank can [`combine`] the complete top-k result set. This is genuinely
/// cross-rank: a rank's output now contains contributions from every other
/// rank's experts, which the old rank-local path could not produce.
///
/// This deliberately uses a single collective round because a `ClusterSession`
/// mounts a single-use `CollState`: two all-gather rounds on one session would
/// both return the first round's data. For sharded tokens, use
/// [`distributed_moe_sharded`] with two fresh sessions.
pub fn distributed_moe<F>(
    inputs: &[Vec<f32>],
    router_logits: &[f32],
    cfg: &ExpertParallelConfig,
    session: &ClusterSession,
    compute: F,
) -> Result<Vec<f32>>
where
    F: Fn(usize, usize, &[f32]) -> Result<Vec<f32>>,
{
    let (routes, dim) = moe_setup(inputs, router_logits, cfg)?;
    if dim == 0 {
        return Ok(Vec::new());
    }
    let payloads = dispatch(inputs, &routes, cfg)?;
    let rank = session.config.rank;
    let local_results = compute_owned(&payloads, cfg, rank, dim, &compute)?;
    let all_results = exchange_results(&local_results, session)?;
    combine(&all_results, &routes, cfg, dim)
}

/// Full all-to-all sequence for **sharded tokens**, where each rank owns a
/// distinct subset of tokens and must ship entries to the ranks that own their
/// experts.
///
/// Requires **two fresh sessions** (`payload_session` and `result_session`)
/// because each `ClusterSession` supports only one collective round:
///
/// 1. [`route`] the local tokens and [`dispatch`] by expert owner.
/// 2. [`exchange_payloads`] on `payload_session` — flatten this rank's dispatch
///    into its own contribution so the gather redistributes every entry.
/// 3. Compute locally the entries whose [`expert_owner`] is this rank.
/// 4. [`exchange_results`] on `result_session` to give every rank all outputs.
/// 5. [`combine`] to rebuild the per-token tensors.
///
/// Token indices must be globally unique across ranks so the dedupe in steps 3
/// and 4 stays unambiguous.
pub fn distributed_moe_sharded<F>(
    inputs: &[Vec<f32>],
    router_logits: &[f32],
    cfg: &ExpertParallelConfig,
    payload_session: &ClusterSession,
    result_session: &ClusterSession,
    compute: F,
) -> Result<Vec<f32>>
where
    F: Fn(usize, usize, &[f32]) -> Result<Vec<f32>>,
{
    let (routes, dim) = moe_setup(inputs, router_logits, cfg)?;
    if dim == 0 {
        return Ok(Vec::new());
    }
    let dispatch = dispatch(inputs, &routes, cfg)?;

    // Contribute every dispatched entry from this rank, not just the slice it
    // owns. After the gather, `expert_owner` implements the all-to-all routing
    // using only all-gather.
    let contribution: Vec<(usize, usize, Vec<f32>)> = dispatch.into_iter().flatten().collect();
    let mut to_exchange: Vec<Vec<(usize, usize, Vec<f32>)>> =
        (0..cfg.world_size).map(|_| Vec::new()).collect();
    to_exchange[cfg.rank] = contribution;
    let gathered = exchange_payloads(&to_exchange, payload_session)?;

    let rank = result_session.config.rank;
    let local_results = compute_owned(&gathered, cfg, rank, dim, &compute)?;
    let all_results = exchange_results(&local_results, result_session)?;
    combine(&all_results, &routes, cfg, dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expert_output(expert: usize, token: &[f32]) -> Vec<f32> {
        token
            .iter()
            .map(|&v| v * (expert as f32 + 1.0) + 0.25)
            .collect()
    }

    #[test]
    fn dispatch_combine_matches_serial_moe() {
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        cfg.validate().unwrap();
        assert_eq!(cfg.experts_per_rank, 2);
        assert_eq!(expert_owner(0, &cfg), 0);
        assert_eq!(expert_owner(1, &cfg), 0);
        assert_eq!(expert_owner(2, &cfg), 1);
        assert_eq!(expert_owner(3, &cfg), 1);

        let dim = 2;
        let tokens: Vec<Vec<f32>> = vec![vec![0.5, -1.0], vec![0.25, 0.75], vec![-0.5, 2.0]];
        // token 0 -> experts {0,2}, token 1 -> {3,1}, token 2 -> {2,3}
        let logits = vec![
            3.0, 1.0, 2.0, 0.0, //
            0.0, 2.0, 1.0, 3.0, //
            1.0, 0.0, 3.0, 2.0, //
        ];

        let routes = route(&logits, &cfg).unwrap();
        assert_eq!(routes.len(), tokens.len());
        assert!(routes.iter().all(|r| r.len() == cfg.top_k));
        for r in &routes {
            let sum: f32 = r.iter().map(|&(_, w)| w).sum();
            assert!((sum - 1.0).abs() < 1e-6);
        }

        let payloads = dispatch(&tokens, &routes, &cfg).unwrap();
        assert_eq!(payloads.len(), cfg.world_size);
        let total: usize = payloads.iter().map(|p| p.len()).sum();
        assert_eq!(total, tokens.len() * cfg.top_k);
        // Every payload entry lands on the rank that owns its expert.
        for (rank, payload) in payloads.iter().enumerate() {
            for (_, expert, vec) in payload {
                assert_eq!(expert_owner(*expert, &cfg), rank);
                assert_eq!(vec.len(), dim);
            }
        }

        // Simulate expert compute on each rank, then combine.
        let mut local_results: Vec<(usize, usize, Vec<f32>)> = Vec::new();
        for payload in &payloads {
            for (t, expert, vec) in payload {
                local_results.push((*t, *expert, expert_output(*expert, vec)));
            }
        }
        let got = combine(&local_results, &routes, &cfg, dim).unwrap();

        // Serial MoE reference using the same router + expert function.
        let mut expected = vec![0.0f32; tokens.len() * dim];
        for (t, row) in routes.iter().enumerate() {
            for (expert, w) in row {
                let y = expert_output(*expert, &tokens[t]);
                for i in 0..dim {
                    expected[t * dim + i] += w * y[i];
                }
            }
        }
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6, "combine {} != serial {}", a, b);
        }
        assert!(got.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn stats_counts_assignments_and_busiest_rank() {
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        let tokens = vec![vec![1.0], vec![2.0]];
        let logits = vec![1.0, 0.0, 0.5, 0.2, 0.1, 0.9, 0.3, 0.4];
        let routes = route(&logits, &cfg).unwrap();
        let payloads = dispatch(&tokens, &routes, &cfg).unwrap();
        let s = stats(&payloads);
        let total: usize = payloads.iter().map(|p| p.len()).sum();
        assert_eq!(s.dispatched, total as u64);
        assert_eq!(s.received, total as u64);
        assert_eq!(
            s.max_tokens_per_rank,
            payloads.iter().map(|p| p.len()).max().unwrap()
        );
        assert!(s.max_tokens_per_rank <= total);
    }

    #[test]
    fn validation_errors() {
        assert!(ExpertParallelConfig::new(0, 0, 4, 2).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 2, 4, 2).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 0, 0, 2).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 0, 4, 0).validate().is_err());
        assert!(ExpertParallelConfig::new(2, 0, 4, 5).validate().is_err());
        ExpertParallelConfig::new(2, 1, 4, 2).validate().unwrap();

        // Non-divisible sharding still covers every expert.
        let odd = ExpertParallelConfig::new(3, 0, 4, 2);
        odd.validate().unwrap();
        assert_eq!(odd.experts_per_rank, 2);
        assert_eq!(expert_owner(3, &odd), 1);
        assert!(route(&[1.0, 2.0, 3.0], &odd).is_err());
    }

    #[test]
    fn combine_missing_results_are_zero_and_bad_shapes_rejected() {
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        let tokens = vec![vec![1.0, 2.0]];
        let logits = vec![1.0, 2.0, 0.0, 0.0];
        let routes = route(&logits, &cfg).unwrap();

        assert_eq!(combine(&[], &routes, &cfg, 2).unwrap(), vec![0.0, 0.0]);

        let expert = routes[0][0].0;
        let w = routes[0][0].1;
        let partial = vec![(0usize, expert, expert_output(expert, &tokens[0]))];
        let got = combine(&partial, &routes, &cfg, 2).unwrap();
        let expected: Vec<f32> = expert_output(expert, &tokens[0])
            .iter()
            .map(|v| w * v)
            .collect();
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6);
        }

        assert!(combine(&partial, &routes, &cfg, 0).is_err());
        assert!(combine(&[(0usize, expert, vec![1.0])], &routes, &cfg, 2).is_err());
        assert!(combine(&[(9usize, expert, vec![1.0, 2.0])], &routes, &cfg, 2).is_err());
        assert!(dispatch(&tokens, &[], &cfg).is_err());
    }

    // --- cross-rank exchange tests -----------------------------------------

    use novium_virt_execution::cluster::ClusterConfig;

    fn one_rank_session() -> ClusterSession {
        ClusterSession::start(ClusterConfig {
            peers: vec!["127.0.0.1:1".into()],
            rank: 0,
            endpoint: "127.0.0.1:1".into(),
        })
        .unwrap()
    }

    /// Start one shared collective coordinator on an ephemeral loopback port.
    /// All ranks submit to that coordinator, so no per-rank bind races occur.
    fn test_cluster(n: usize) -> Vec<ClusterSession> {
        use novium_virt_rdma::collectives::CollState;
        use std::sync::Arc;
        let state = Arc::new(CollState::new(n));
        let (port, _server) =
            novium_virt_rdma::serve_tcp("127.0.0.1:0", CollState::handler(state)).unwrap();
        let endpoint = format!("127.0.0.1:{port}");
        std::thread::sleep(std::time::Duration::from_millis(50));
        let peers = vec![endpoint.clone(); n];
        (0..n)
            .map(|rank| {
                ClusterSession::without_server(ClusterConfig {
                    peers: peers.clone(),
                    rank,
                    endpoint: endpoint.clone(),
                })
            })
            .collect()
    }

    #[test]
    fn serialize_decode_roundtrip_two_ranks() {
        let rank0: Vec<(usize, usize, Vec<f32>)> = vec![(0, 1, vec![0.5, -1.0]), (2, 3, vec![2.0])];
        let rank1: Vec<(usize, usize, Vec<f32>)> =
            vec![(1, 0, vec![-3.0, 4.0, 5.0]), (3, 2, vec![])];
        let payloads = vec![rank0.clone(), rank1.clone()];

        // Mimic what all_gather returns: each contribution serialized in turn
        // and concatenated in rank order.
        let mut gathered = serialize_entries(local_slice(&payloads, 0)).unwrap();
        gathered.extend_from_slice(&serialize_entries(local_slice(&payloads, 1)).unwrap());

        let decoded = decode_gathered(&gathered, 2).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0], rank0);
        assert_eq!(decoded[1], rank1);

        // Large-but-valid u32 bit patterns survive the f32 transport exactly.
        let big: Vec<(usize, usize, Vec<f32>)> = vec![(u32::MAX as usize, 7, vec![1.0])];
        let buf = serialize_entries(&big).unwrap();
        assert_eq!(decode_gathered(&buf, 1).unwrap()[0], big);
    }

    #[test]
    fn single_rank_exchange_is_identity_and_deduped() {
        let session = one_rank_session();
        let payloads: Vec<Vec<(usize, usize, Vec<f32>)>> = vec![vec![(0, 0, vec![1.0, 2.0])]];
        assert_eq!(exchange_payloads(&payloads, &session).unwrap(), payloads);

        // Single rank still dedupes by (token, expert), keeping the first.
        let results = vec![(0, 0, vec![1.0]), (0, 0, vec![9.0]), (1, 0, vec![2.0])];
        assert_eq!(
            exchange_results(&results, &session).unwrap(),
            vec![(0, 0, vec![1.0]), (1, 0, vec![2.0])]
        );
        assert!(local_slice(&payloads, 5).is_empty());

        // Owner-based regrouping works even on the identity path: the single
        // contribution is split by expert_owner into two owner slots.
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        let mixed = vec![vec![(0usize, 0usize, vec![1.0]), (1, 3, vec![2.0])]];
        let by_owner = exchange_payloads_by_owner(&mixed, &cfg, &session).unwrap();
        assert_eq!(by_owner[0], vec![(0, 0, vec![1.0])]);
        assert_eq!(by_owner[1], vec![(1, 3, vec![2.0])]);
    }

    #[test]
    fn malformed_gathered_buffers_rejected() {
        let valid = vec![(0usize, 1usize, vec![1.0, 2.0])];
        let buf = serialize_entries(&valid).unwrap();

        // Missing header / truncated vector / truncated count all fail.
        assert!(decode_gathered(&buf[..buf.len() - 1], 1).is_err());
        assert!(decode_gathered(&[], 1).is_err());
        assert!(decode_gathered(&buf, 2).is_err());

        // Trailing words after the declared ranks are rejected.
        let mut trailing = buf.clone();
        trailing.push(0.0);
        assert!(decode_gathered(&trailing, 1).is_err());

        // A bogus length smaller than the data is treated as trailing data,
        // while an oversized length is a truncation error. Both are rejected.
        let mut bad_len = buf.clone();
        bad_len[3] = f32::from_bits(1000);
        assert!(decode_gathered(&bad_len, 1).is_err());

        // A huge entry count must not allocate or read past the buffer.
        let mut bad_count = vec![f32::from_bits(u32::MAX)];
        bad_count.extend_from_slice(&buf);
        assert!(decode_gathered(&bad_count, 1).is_err());

        // Indices that cannot be represented as u32 are rejected on serialize.
        let huge = vec![(usize::MAX, 0usize, vec![0.0])];
        assert!(serialize_entries(&huge).is_err());
    }

    #[test]
    fn cross_rank_collectives_over_tcp() {
        // Round 1: exchange payload contributions.
        let sessions = test_cluster(2);
        let payloads: Vec<Vec<(usize, usize, Vec<f32>)>> = vec![
            vec![(0, 0, vec![1.0, 2.0]), (1, 1, vec![3.0, 4.0])],
            vec![(2, 2, vec![5.0, 6.0]), (3, 3, vec![7.0, 8.0])],
        ];
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(payloads.clone())
            .map(|(session, contribution)| {
                let mut to_exchange = vec![Vec::new(); session.config.peers.len()];
                to_exchange[session.config.rank] = contribution;
                std::thread::spawn(move || exchange_payloads(&to_exchange, &session).unwrap())
            })
            .collect();
        let got_payloads: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("rank panicked"))
            .collect();
        for got in got_payloads {
            assert_eq!(got, payloads);
        }

        // Round 2 uses a *fresh* session: CollState is single-use per rank.
        let sessions = test_cluster(2);
        let results: Vec<Vec<(usize, usize, Vec<f32>)>> = vec![
            vec![(0, 0, vec![1.0]), (1, 1, vec![2.0])],
            vec![(0, 2, vec![3.0]), (1, 3, vec![4.0])],
        ];
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(results)
            .map(|(session, local)| {
                std::thread::spawn(move || exchange_results(&local, &session).unwrap())
            })
            .collect();
        let got_results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("rank panicked"))
            .collect();
        let expected = vec![
            (0, 0, vec![1.0]),
            (1, 1, vec![2.0]),
            (0, 2, vec![3.0]),
            (1, 3, vec![4.0]),
        ];
        for got in got_results {
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn distributed_moe_matches_expected_with_real_cluster() {
        // Two ranks, four experts (two per rank), top_k = 2.
        let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
        let tokens = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        // token 0 -> experts {0 (rank 0), 2 (rank 1)}
        // token 1 -> experts {1 (rank 0), 3 (rank 1)}
        let logits = vec![
            3.0, 1.0, 2.0, 0.0, //
            1.0, 3.0, 0.0, 2.0, //
        ];
        let routes = route(&logits, &cfg).unwrap();
        let mut expected = vec![0.0f32; tokens.len() * 2];
        for (t, row) in routes.iter().enumerate() {
            for &(expert, w) in row {
                let y = expert_output(expert, &tokens[t]);
                for i in 0..2 {
                    expected[t * 2 + i] += w * y[i];
                }
            }
        }

        let sessions = test_cluster(2);
        let handles: Vec<_> = sessions
            .into_iter()
            .enumerate()
            .map(|(rank, session)| {
                let cfg = ExpertParallelConfig::new(2, rank, 4, 2);
                let tokens = tokens.clone();
                let logits = logits.clone();
                std::thread::spawn(move || {
                    distributed_moe(&tokens, &logits, &cfg, &session, |expert, _token, vec| {
                        Ok(expert_output(expert, vec))
                    })
                    .unwrap()
                })
            })
            .collect();
        let outputs: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("rank panicked"))
            .collect();
        for got in outputs {
            assert_eq!(got.len(), expected.len());
            for (a, b) in got.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-6, "combined {} != serial {}", a, b);
            }
        }
    }
}
