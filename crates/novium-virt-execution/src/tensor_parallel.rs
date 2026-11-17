//! CPU tensor-parallel linear algebra with sharded weights and all-reduce.
//!
//! Weights are stored row-major as a `[out_dim, in_dim]` matrix (one row per
//! output feature, one column per input feature). Two sharding strategies are
//! provided:
//!
//! * [`ShardMode::Rows`] splits the *output* rows. Each shard owns a distinct
//!   block of output rows and writes them directly into the result - no
//!   reduction step is required.
//! * [`ShardMode::Columns`] splits the *input* columns. Each shard holds a
//!   compact `[out_dim, shard_in_dim]` matrix and computes a full `[out_dim]`
//!   partial output for every input row. The partials are combined with
//!   [`all_reduce`].
//!
//! The implementation uses `std::thread::scope` to run one worker per shard
//! and is fully deterministic, matching a serial reference to well within
//! `1e-3` for typical activation magnitudes.

use crate::cluster::ClusterSession;
use anyhow::{anyhow, Result};
use novium_virt_rdma::collectives;

/// A contiguous slice of a weight matrix owned by one worker.
///
/// For row shards the matrix is `[out_dim, in_dim]` and `out_offset` is the
/// first output row this shard is responsible for. For column shards the
/// matrix is `[out_dim, shard_in_dim]` and `out_offset` is the first *input*
/// column this shard consumes (i.e. the column offset into the full input).
#[derive(Debug, Clone)]
pub struct TensorShard {
    pub weights: Vec<f32>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub out_offset: usize,
}

/// Split a `[out_dim, in_dim]` row-major weight matrix by output rows.
///
/// Output rows are distributed as evenly as possible (the first shards get
/// the remainder). No weight is duplicated and the shards tile the full
/// output dimension via their `out_offset` values.
pub fn shard_by_rows(
    weights: &[f32],
    in_dim: usize,
    out_dim: usize,
    shards: usize,
) -> Vec<TensorShard> {
    if in_dim == 0 || out_dim == 0 || weights.len() < in_dim * out_dim {
        return Vec::new();
    }
    let shards = shards.max(1);
    let base = out_dim / shards;
    let remainder = out_dim % shards;

    let mut result = Vec::with_capacity(shards);
    let mut out_offset = 0usize;
    for s in 0..shards {
        let rows = base + usize::from(s < remainder);
        let start = out_offset * in_dim;
        let end = (out_offset + rows) * in_dim;
        result.push(TensorShard {
            weights: weights[start..end].to_vec(),
            in_dim,
            out_dim: rows,
            out_offset,
        });
        out_offset += rows;
    }
    result
}

/// Split a `[out_dim, in_dim]` row-major weight matrix by input columns.
///
/// Each produced shard stores a compact `[out_dim, shard_in_dim]` matrix whose
/// columns come from a contiguous slice of the original input dimension. Every
/// shard therefore produces a full `[out_dim]` partial result for each input
/// row; callers must combine the partials with [`all_reduce`]. `out_offset`
/// carries the input-column start of the shard.
pub fn shard_by_columns(
    weights: &[f32],
    in_dim: usize,
    out_dim: usize,
    shards: usize,
) -> Vec<TensorShard> {
    if in_dim == 0 || out_dim == 0 || weights.len() < in_dim * out_dim {
        return Vec::new();
    }
    let shards = shards.max(1);
    let base = in_dim / shards;
    let remainder = in_dim % shards;

    let mut result = Vec::with_capacity(shards);
    let mut in_offset = 0usize;
    for s in 0..shards {
        let cols = base + usize::from(s < remainder);
        let mut compact = Vec::with_capacity(out_dim * cols);
        for o in 0..out_dim {
            let row_start = o * in_dim + in_offset;
            compact.extend_from_slice(&weights[row_start..row_start + cols]);
        }
        result.push(TensorShard {
            weights: compact,
            in_dim: cols,
            out_dim,
            out_offset: in_offset,
        });
        in_offset += cols;
    }
    result
}

/// Which dimension of the weight matrix was sharded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardMode {
    Rows,
    Columns,
}

/// A tensor-parallel matmul configuration.
#[derive(Debug, Clone)]
pub struct TensorParallel {
    pub shards: usize,
    pub mode: ShardMode,
}

/// Sum a set of equally-sized partial results elementwise (the all-reduce
/// step used by [`ShardMode::Columns`]). Returns an empty vector when there
/// are no partials.
pub fn all_reduce(partials: &[Vec<f32>]) -> Vec<f32> {
    let Some(first) = partials.first() else {
        return Vec::new();
    };
    let mut acc = vec![0.0f32; first.len()];
    for partial in partials {
        for (a, v) in acc.iter_mut().zip(partial.iter()) {
            *a += *v;
        }
    }
    acc
}

/// Compute one shard's contribution to the matmul.
///
/// Returns a `[rows, shard.out_dim]` block. For row shards this block is
/// placed at the shard's output-row offset; for column shards every block is
/// full-width and the blocks are summed by all-reduce.
fn compute_shard(
    shard: &TensorShard,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    mode: ShardMode,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * shard.out_dim];
    for r in 0..rows {
        // Column shards consume a contiguous input-column window; row shards
        // consume the full input for the row.
        let (x_start, dot_len) = match mode {
            ShardMode::Rows => (r * in_dim, in_dim),
            ShardMode::Columns => (r * in_dim + shard.out_offset, shard.in_dim),
        };
        let x_row = &x[x_start..x_start + dot_len];

        for o in 0..shard.out_dim {
            let w_row = &shard.weights[o * dot_len..(o + 1) * dot_len];
            let mut sum = 0.0f32;
            for k in 0..dot_len {
                sum += w_row[k] * x_row[k];
            }
            out[r * shard.out_dim + o] = sum;
        }
    }
    out
}

impl TensorParallel {
    /// Multiply `x` (`[rows, in_dim]`, row-major) by a sharded weight matrix,
    /// producing `[rows, out_dim]`.
    ///
    /// One scoped worker thread is spawned per shard. In [`ShardMode::Rows`]
    /// each worker fills a distinct block of output rows and the blocks are
    /// concatenated. In [`ShardMode::Columns`] each worker produces a full
    /// output and the workers' outputs are combined via [`all_reduce`].
    pub fn matmul(
        &self,
        x: &[f32],
        shards: &[TensorShard],
        rows: usize,
        out_dim: usize,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; rows * out_dim];
        if rows == 0 || shards.is_empty() {
            return Ok(out);
        }
        if x.len() % rows != 0 {
            return Err(anyhow!(
                "input length {} is not divisible by rows {}",
                x.len(),
                rows
            ));
        }
        let in_dim = x.len() / rows;

        for shard in shards {
            match self.mode {
                ShardMode::Rows if shard.in_dim != in_dim => {
                    return Err(anyhow!(
                        "row shard in_dim {} does not match input in_dim {}",
                        shard.in_dim,
                        in_dim
                    ));
                }
                ShardMode::Columns if shard.out_dim != out_dim => {
                    return Err(anyhow!(
                        "column shard out_dim {} does not match requested out_dim {}",
                        shard.out_dim,
                        out_dim
                    ));
                }
                _ => {}
            }
        }

        let mut partials: Vec<Vec<f32>> = Vec::with_capacity(shards.len());
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(shards.len());
            for shard in shards.iter() {
                let worker_x: &[f32] = x;
                handles.push(
                    scope.spawn(move || compute_shard(shard, worker_x, rows, in_dim, self.mode)),
                );
            }
            for handle in handles {
                partials.push(
                    handle
                        .join()
                        .map_err(|_| anyhow!("tensor-parallel worker thread panicked"))?,
                );
            }
            Ok(())
        })?;

        match self.mode {
            ShardMode::Rows => {
                // Concatenate the per-shard output-row blocks in offset order.
                for (shard, partial) in shards.iter().zip(partials.iter()) {
                    for r in 0..rows {
                        for j in 0..shard.out_dim {
                            out[r * out_dim + shard.out_offset + j] =
                                partial[r * shard.out_dim + j];
                        }
                    }
                }
            }
            ShardMode::Columns => {
                out = all_reduce(&partials);
            }
        }

        Ok(out)
    }

    /// Distributed matmul that runs the cross-node collective *inside* the
    /// inference graph.
    ///
    /// The local contribution is computed with [`TensorParallel::matmul`] over
    /// this rank's `shards`. It is then combined across the cluster with the
    /// RDMA collectives mounted by `session`:
    ///
    /// * [`ShardMode::Columns`] — each rank holds a slice of the input columns
    ///   and therefore computes a full `[rows, out_dim]` partial. An
    ///   all-reduce sums the partials; the sum is returned directly.
    /// * [`ShardMode::Rows`] — each rank computes a `[rows, out_dim]` block of
    ///   *output rows* (distinct input rows). An all-gather concatenates the
    ///   blocks in rank order into `[rows * n_ranks, out_dim]`; the caller must
    ///   interpret the gathered output rows in rank order (rank 0 first, then
    ///   rank 1, ...).
    ///
    /// When there is at most one peer the call is network-free and simply
    /// returns the local result unchanged.
    pub fn matmul_distributed(
        &self,
        x: &[f32],
        shards: &[TensorShard],
        rows: usize,
        out_dim: usize,
        session: &ClusterSession,
    ) -> Result<Vec<f32>> {
        // 1. Local contribution using the existing, deterministic matmul.
        let local = self.matmul(x, shards, rows, out_dim)?;

        let peers = &session.config.peers;
        if peers.len() <= 1 {
            // No peers: identity path, no network traffic.
            return Ok(local);
        }

        let rank = session.config.rank;
        match self.mode {
            ShardMode::Columns => {
                // `local` is already a full [rows, out_dim] partial; sum all
                // ranks' partials elementwise.
                collectives::all_reduce(peers, rank, &local)
            }
            ShardMode::Rows => {
                // `local` is this rank's [rows, out_dim] block. all_gather
                // concatenates every rank's block in rank order, yielding
                // [rows * n_ranks, out_dim].
                let gathered = collectives::all_gather(peers, rank, &local)?;
                Ok(gathered)
            }
        }
    }
}

/// A description of a device's currently free memory, used for placement.
#[derive(Debug, Clone)]
pub struct PlacementHint {
    pub device_id: String,
    pub vram_free_bytes: u64,
    pub ram_free_bytes: u64,
}

/// Distribute `total_weight_bytes` across devices proportionally to free
/// memory, preferring VRAM and falling back to RAM only when the aggregate
/// VRAM is exhausted.
///
/// Returns `(device_id, bytes)` pairs - one per hint, in the same order.
/// Integer rounding remainders are handed out deterministically to the first
/// devices so the returned byte counts sum exactly to `total_weight_bytes`.
pub fn plan_shards(hints: &[PlacementHint], total_weight_bytes: u64) -> Vec<(String, u64)> {
    if hints.is_empty() {
        return Vec::new();
    }

    let total = total_weight_bytes as u128;
    let total_vram: u128 = hints.iter().map(|h| h.vram_free_bytes as u128).sum();
    let total_ram: u128 = hints.iter().map(|h| h.ram_free_bytes as u128).sum();

    let mut allocation = vec![0u128; hints.len()];

    // VRAM first: hand out at most the aggregate free VRAM, proportional to
    // each device's VRAM.
    let vram_share = total.min(total_vram);
    if total_vram > 0 {
        for (hint, bytes) in hints.iter().zip(allocation.iter_mut()) {
            *bytes += vram_share * hint.vram_free_bytes as u128 / total_vram;
        }
    }

    // Anything that does not fit in VRAM spills over to RAM proportionally.
    let overflow = total.saturating_sub(total_vram);
    if overflow > 0 && total_ram > 0 {
        for (hint, bytes) in hints.iter().zip(allocation.iter_mut()) {
            *bytes += overflow * hint.ram_free_bytes as u128 / total_ram;
        }
    }

    // Hand out any integer-division remainder one byte at a time, in order.
    let assigned: u128 = allocation.iter().sum();
    let mut leftover = total.saturating_sub(assigned);
    for bytes in allocation.iter_mut() {
        if leftover == 0 {
            break;
        }
        *bytes += 1;
        leftover -= 1;
    }

    hints
        .iter()
        .zip(allocation)
        .map(|(hint, bytes)| (hint.device_id.clone(), bytes as u64))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::ClusterConfig;

    fn sample_weight(out_dim: usize, in_dim: usize) -> Vec<f32> {
        (0..out_dim * in_dim)
            .map(|i| ((i as f32) * 0.37) % 11.0 - 5.0)
            .collect()
    }

    fn sample_input(rows: usize, in_dim: usize) -> Vec<f32> {
        (0..rows * in_dim)
            .map(|i| ((i as f32) * 0.29) % 7.0 - 3.0)
            .collect()
    }

    fn serial_matmul(
        weights: &[f32],
        x: &[f32],
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Vec<f32> {
        let mut y = vec![0.0f32; rows * out_dim];
        for r in 0..rows {
            for o in 0..out_dim {
                let mut sum = 0.0f32;
                for k in 0..in_dim {
                    sum += weights[o * in_dim + k] * x[r * in_dim + k];
                }
                y[r * out_dim + o] = sum;
            }
        }
        y
    }

    fn assert_close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (av, bv)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (av - bv).abs() <= 1e-3,
                "mismatch at {}: {} vs {}",
                i,
                av,
                bv
            );
        }
    }

    #[test]
    fn rows_shards_match_serial_for_three_shards() {
        let (rows, in_dim, out_dim) = (2usize, 4usize, 6usize);
        let weights = sample_weight(out_dim, in_dim);
        let x = sample_input(rows, in_dim);
        let serial = serial_matmul(&weights, &x, rows, in_dim, out_dim);

        let shards = shard_by_rows(&weights, in_dim, out_dim, 3);
        assert_eq!(shards.len(), 3);
        assert_eq!(
            shards.iter().map(|s| s.out_offset).collect::<Vec<_>>(),
            vec![0, 2, 4]
        );
        assert_eq!(shards.iter().map(|s| s.out_dim).sum::<usize>(), out_dim);

        let tp = TensorParallel {
            shards: 3,
            mode: ShardMode::Rows,
        };
        let got = tp.matmul(&x, &shards, rows, out_dim).unwrap();
        assert_close(&got, &serial);
    }

    #[test]
    fn columns_plus_all_reduce_match_serial() {
        let (rows, in_dim, out_dim) = (3usize, 4usize, 5usize);
        let weights = sample_weight(out_dim, in_dim);
        let x = sample_input(rows, in_dim);
        let serial = serial_matmul(&weights, &x, rows, in_dim, out_dim);

        let shards = shard_by_columns(&weights, in_dim, out_dim, 3);
        assert_eq!(shards.len(), 3);
        assert_eq!(
            shards.iter().map(|s| s.out_offset).collect::<Vec<_>>(),
            vec![0, 2, 3]
        );
        assert_eq!(shards.iter().map(|s| s.in_dim).sum::<usize>(), in_dim);
        for shard in &shards {
            assert_eq!(shard.out_dim, out_dim);
        }

        let partials: Vec<Vec<f32>> = shards
            .iter()
            .map(|s| {
                let tp = TensorParallel {
                    shards: 3,
                    mode: ShardMode::Columns,
                };
                tp.matmul(&x, std::slice::from_ref(s), rows, out_dim)
                    .unwrap()
            })
            .collect();
        let reduced = all_reduce(&partials);
        assert_close(&reduced, &serial);

        // And via the full parallel path.
        let tp = TensorParallel {
            shards: 3,
            mode: ShardMode::Columns,
        };
        assert_close(&tp.matmul(&x, &shards, rows, out_dim).unwrap(), &serial);
    }

    #[test]
    fn uneven_dims_match_serial() {
        let (rows, in_dim, out_dim, shard_count) = (3usize, 5usize, 7usize, 3usize);
        let weights = sample_weight(out_dim, in_dim);
        let x = sample_input(rows, in_dim);
        let serial = serial_matmul(&weights, &x, rows, in_dim, out_dim);

        let row_shards = shard_by_rows(&weights, in_dim, out_dim, shard_count);
        assert_eq!(
            row_shards.iter().map(|s| s.out_dim).collect::<Vec<_>>(),
            vec![3, 2, 2]
        );
        let rows_tp = TensorParallel {
            shards: shard_count,
            mode: ShardMode::Rows,
        };
        assert_close(
            &rows_tp.matmul(&x, &row_shards, rows, out_dim).unwrap(),
            &serial,
        );

        let col_shards = shard_by_columns(&weights, in_dim, out_dim, shard_count);
        assert_eq!(
            col_shards.iter().map(|s| s.in_dim).collect::<Vec<_>>(),
            vec![2, 2, 1]
        );
        let cols_tp = TensorParallel {
            shards: shard_count,
            mode: ShardMode::Columns,
        };
        assert_close(
            &cols_tp.matmul(&x, &col_shards, rows, out_dim).unwrap(),
            &serial,
        );
    }

    #[test]
    fn placement_respects_ram_fallback() {
        let hints = vec![
            PlacementHint {
                device_id: "gpu-0".into(),
                vram_free_bytes: 1_000,
                ram_free_bytes: 0,
            },
            PlacementHint {
                device_id: "cpu-0".into(),
                vram_free_bytes: 0,
                ram_free_bytes: 3_000,
            },
            PlacementHint {
                device_id: "empty".into(),
                vram_free_bytes: 0,
                ram_free_bytes: 0,
            },
        ];

        // 1500 bytes: 1000 fits in VRAM, the remaining 500 spills to RAM.
        let plan = plan_shards(&hints, 1_500);
        assert_eq!(plan.len(), 3);
        let gpu = &plan[0];
        let cpu = &plan[1];
        assert_eq!(gpu.0, "gpu-0");
        assert_eq!(cpu.0, "cpu-0");
        assert_eq!(gpu.1, 1_000);
        assert_eq!(cpu.1, 500);
        assert_eq!(plan[2].1, 0);
        assert_eq!(plan.iter().map(|p| p.1).sum::<u64>(), 1_500);
    }

    #[test]
    fn placement_prefers_vram_when_it_fits() {
        let hints = vec![
            PlacementHint {
                device_id: "gpu-0".into(),
                vram_free_bytes: 3_000,
                ram_free_bytes: 0,
            },
            PlacementHint {
                device_id: "gpu-1".into(),
                vram_free_bytes: 1_000,
                ram_free_bytes: 10_000,
            },
        ];
        // 800 bytes all fit in the aggregate 4000 bytes of VRAM, split 3:1.
        let plan = plan_shards(&hints, 800);
        assert_eq!(plan[0].1, 600);
        assert_eq!(plan[1].1, 200);
        assert_eq!(plan.iter().map(|p| p.1).sum::<u64>(), 800);
    }

    #[test]
    fn empty_inputs_are_handled() {
        let tp = TensorParallel {
            shards: 1,
            mode: ShardMode::Rows,
        };
        assert!(tp.matmul(&[], &[], 0, 0).unwrap().is_empty());
        assert!(all_reduce(&[]).is_empty());
        assert!(plan_shards(&[], 100).is_empty());
        assert!(shard_by_rows(&[], 0, 0, 1).is_empty());
        assert!(shard_by_columns(&[], 0, 0, 1).is_empty());
    }

    /// Reserve `n` ephemeral loopback ports, release them, then start a real
    /// `ClusterSession` (which mounts `serve_tcp` + `CollState`) on each. The
    /// returned order is rank order.
    fn test_cluster(n: usize) -> Vec<ClusterSession> {
        let listeners: Vec<_> = (0..n)
            .map(|_| std::net::TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let peers: Vec<String> = listeners
            .iter()
            .map(|l| format!("127.0.0.1:{}", l.local_addr().unwrap().port()))
            .collect();
        drop(listeners); // free the ports so `serve_tcp` can bind them

        (0..n)
            .map(|rank| {
                let config = ClusterConfig {
                    peers: peers.clone(),
                    rank,
                    endpoint: peers[rank].clone(),
                };
                ClusterSession::start(config).unwrap()
            })
            .collect()
    }

    /// Run one `matmul_distributed` per rank concurrently and return each
    /// rank's result (in rank order). Collectives block until all ranks have
    /// submitted, so the calls must overlap.
    fn run_distributed(
        mode: ShardMode,
        locals: Vec<(Vec<f32>, Vec<TensorShard>, usize, usize)>,
    ) -> Vec<Vec<f32>> {
        let sessions = test_cluster(locals.len());
        let mut threads = Vec::with_capacity(locals.len());
        for (session, local) in sessions.into_iter().zip(locals) {
            threads.push(std::thread::spawn(move || {
                let (x, shards, rows, out_dim) = local;
                let tp = TensorParallel {
                    shards: session.config.peers.len(),
                    mode,
                };
                tp.matmul_distributed(&x, &shards, rows, out_dim, &session)
                    .unwrap()
            }));
        }
        threads
            .into_iter()
            .map(|t| t.join().expect("rank panicked"))
            .collect()
    }

    #[test]
    fn distributed_single_rank_is_identity() {
        let (rows, in_dim, out_dim) = (2usize, 4usize, 5usize);
        let weights = sample_weight(out_dim, in_dim);
        let x = sample_input(rows, in_dim);
        let serial = serial_matmul(&weights, &x, rows, in_dim, out_dim);

        // One peer starts no server; matmul_distributed must not touch the
        // network and must match the local matmul for both shard modes.
        let session = ClusterSession::start(ClusterConfig {
            peers: vec!["127.0.0.1:1".into()],
            rank: 0,
            endpoint: "127.0.0.1:1".into(),
        })
        .unwrap();

        for mode in [ShardMode::Rows, ShardMode::Columns] {
            let shards = match mode {
                ShardMode::Rows => shard_by_rows(&weights, in_dim, out_dim, 1),
                ShardMode::Columns => shard_by_columns(&weights, in_dim, out_dim, 1),
            };
            let tp = TensorParallel { shards: 1, mode };
            let local = tp.matmul(&x, &shards, rows, out_dim).unwrap();
            let got = tp
                .matmul_distributed(&x, &shards, rows, out_dim, &session)
                .unwrap();
            assert_close(&got, &local);
            assert_close(&got, &serial);
        }
    }

    #[test]
    fn distributed_columns_three_ranks_match_serial() {
        let (rows, in_dim, out_dim) = (2usize, 6usize, 4usize);
        let weights = sample_weight(out_dim, in_dim);
        let x = sample_input(rows, in_dim);
        let serial = serial_matmul(&weights, &x, rows, in_dim, out_dim);

        // Each rank owns one input-column shard and the full input batch, so
        // its local matmul is a full [rows, out_dim] partial. all-reduce sums
        // the three partials into the correct full result.
        let locals: Vec<_> = shard_by_columns(&weights, in_dim, out_dim, 3)
            .into_iter()
            .map(|s| (x.clone(), vec![s], rows, out_dim))
            .collect();

        for got in run_distributed(ShardMode::Columns, locals) {
            assert_close(&got, &serial);
        }
    }

    #[test]
    fn distributed_rows_three_ranks_match_serial() {
        let (in_dim, out_dim, per_rank_rows) = (4usize, 5usize, 2usize);
        let total_rows = per_rank_rows * 3;
        let weights = sample_weight(out_dim, in_dim);
        let x = sample_input(total_rows, in_dim);
        let serial = serial_matmul(&weights, &x, total_rows, in_dim, out_dim);

        // Each rank owns a distinct block of input rows and a shard covering
        // all output features, so its local matmul is [per_rank_rows, out_dim].
        let full_shards = shard_by_rows(&weights, in_dim, out_dim, 1);
        let locals: Vec<_> = (0..3)
            .map(|rank| {
                let start = rank * per_rank_rows * in_dim;
                let end = (rank + 1) * per_rank_rows * in_dim;
                (
                    x[start..end].to_vec(),
                    full_shards.clone(),
                    per_rank_rows,
                    out_dim,
                )
            })
            .collect();

        // all_gather concatenates the rank blocks in rank order, reconstructing
        // the full [total_rows, out_dim] result.
        for got in run_distributed(ShardMode::Rows, locals) {
            assert_close(&got, &serial);
        }
    }
}
