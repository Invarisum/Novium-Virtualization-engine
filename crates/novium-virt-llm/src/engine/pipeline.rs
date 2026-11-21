//! Cross-node layer pipeline parallelism (stage-parallel decoding).
//!
//! The model's transformer layers are split into contiguous ranges, one range
//! per stage / node. Every stage runs its own [`PipelineCompute::forward_range`]
//! on an existing hidden vector and ships the resulting hidden activations to
//! the next stage over framed TCP. No stage embeds tokens or applies the output
//! head — those stay on the first / last stage of the surrounding engine.
//!
//! # Wire protocol
//!
//! One frame per request, carried inside
//! [`novium_virt_rdma::TcpEndpoint`]'s 8-byte length framing:
//!
//! ```text
//! [u64 req_id][u64 dim][f32 x dim]   (all little-endian)
//! ```
//!
//! `dim` is the element count of the hidden vector (not a byte length), which
//! lets the receiver validate the payload before handing it to the engine.
//!
//! # Blocking semantics
//!
//! * [`PipelineEngine::run_stage`] on a non-first stage **blocks** until the
//!   previous stage's frame for the same `req_id` has been decoded into the
//!   mailbox by the receiver thread (bounded by [`RECV_TIMEOUT`], after which
//!   it returns an error rather than hanging forever). Once it wakes, the
//!   received hidden vector is used *instead of* the caller's `hidden`.
//! * Sending to the next stage (any non-last stage) is a blocking connect +
//!   framed send on the calling thread.
//! * [`PipelineEngine::start_receiver`] spawns a detached accept loop that
//!   lives until the listener is dropped / the process exits. It accepts one
//!   connection per request and writes decoded frames into the shared mailbox;
//!   it never runs model compute itself.
//!
//! [`forward_pipeline`] is a network-free convenience that runs the same layer
//! partitioning sequentially in one process — handy for tests and for
//! verifying the partitioning math.

use anyhow::{bail, Result};
use novium_virt_rdma::MAX_TCP_FRAME_SIZE;
use std::collections::HashMap;
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// How long [`PipelineEngine::run_stage`] waits for the previous stage's
/// activations before giving up. Prevents a single dead peer from hanging a
/// decode slot forever.
pub const RECV_TIMEOUT: Duration = Duration::from_secs(300);

/// Byte length of the pipeline frame header: two little-endian `u64`s
/// `(req_id, dim)`.
const FRAME_HEADER_LEN: usize = 16;

/// Poll interval while waiting on the mailbox.
const MAILBOX_POLL: Duration = Duration::from_millis(1);

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// One stage of the pipeline: where the previous stage sends its activations
/// and which half-open layer range `[start_layer, end_layer)` this stage owns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageConfig {
    /// `host:port` of the next stage's receiver. For the last stage this is
    /// unused and may be empty.
    pub peer_endpoint: String,
    /// First layer this stage runs (inclusive).
    pub start_layer: usize,
    /// One past the last layer this stage runs (exclusive).
    pub end_layer: usize,
}

/// Topology and placement for a pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineConfig {
    /// Stages in pipeline order. `stages[i]` sends to `stages[i + 1]`.
    pub stages: Vec<StageConfig>,
    /// Index of the stage this process runs.
    pub rank: usize,
    /// Address this stage's receiver binds to (port `0` picks an ephemeral port).
    pub listen: String,
    /// Maximum sequence position accepted by `pos` (0 disables the check).
    pub max_seq_len: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            stages: Vec::new(),
            rank: 0,
            listen: "127.0.0.1:0".to_string(),
            max_seq_len: 4096,
        }
    }
}

// ---------------------------------------------------------------------------
// Compute abstraction
// ---------------------------------------------------------------------------

/// The slice of model computation a single pipeline stage performs.
///
/// Implemented by the engine (the parent wires this up for `InferenceEngine`
/// via its `forward_range` method). Kept as a small public trait so stages can
/// be swapped for mocks in tests.
pub trait PipelineCompute: Send {
    /// Run transformer layers `[start, end)` on `hidden` at token position
    /// `pos` for request `req_id`, returning the post-layers hidden vector.
    /// No embedding and no output head are applied.
    fn forward_range(
        &mut self,
        hidden: &[f32],
        token: u32,
        pos: usize,
        req_id: u64,
        start: usize,
        end: usize,
    ) -> Result<Vec<f32>>;

    /// Hidden-vector element count expected by this stage.
    fn dim(&self) -> usize;
}

// ---------------------------------------------------------------------------
// Engine wrapper
// ---------------------------------------------------------------------------

/// A single pipeline stage: local compute plus its network links.
///
/// # Interior mutability
///
/// The `mailbox` is an `Arc<Mutex<HashMap<req_id, hidden>>>` because two
/// threads touch it concurrently: the receiver thread spawned by
/// [`start_receiver`](PipelineEngine::start_receiver) inserts decoded frames,
/// while [`run_stage`](PipelineEngine::run_stage) on the calling thread
/// removes the frame for the request it is currently decoding. The mutex is
/// held only for the map lookup, never across model compute or socket I/O, so
/// it cannot deadlock the compute path.
pub struct PipelineEngine<E: PipelineCompute> {
    /// The underlying compute engine (e.g. an `InferenceEngine`).
    pub engine: E,
    /// Topology / placement.
    pub config: PipelineConfig,
    /// Received hidden activations, keyed by request id. Shared with the
    /// receiver thread (see above).
    pub mailbox: Arc<Mutex<HashMap<u64, Vec<f32>>>>,
}

impl<E: PipelineCompute> PipelineEngine<E> {
    /// Wrap `engine` in a fresh pipeline stage with an empty mailbox.
    pub fn new(engine: E, config: PipelineConfig) -> Self {
        Self {
            engine,
            config,
            mailbox: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Run this stage's local layer range, receiving the input activations from
    /// the previous stage (if any) and forwarding the output to the next stage
    /// (if any).
    ///
    /// * Rank `0` uses the caller's `hidden` as the embedding input. Every other
    ///   rank ignores `hidden` and blocks until its receiver thread delivers a
    ///   frame for `req_id` into the mailbox, then uses that vector instead.
    /// * The returned vector is this stage's output *before* it is sent onward,
    ///   so the last stage can feed it to the output head locally.
    ///
    /// See the module docs for the full blocking behaviour.
    pub fn run_stage(
        &mut self,
        hidden: &[f32],
        token: u32,
        pos: usize,
        req_id: u64,
    ) -> Result<Vec<f32>> {
        validate_config(&self.config, self.config.stages.len())?;
        check_pos(&self.config, pos)?;

        // Receive from the previous stage. This blocks until the frame arrives
        // (or times out); the caller's `hidden` is ignored when we are not rank 0.
        let input = if self.config.rank == 0 {
            hidden.to_vec()
        } else {
            await_hidden(&self.mailbox, req_id, RECV_TIMEOUT)?
        };

        let stage = &self.config.stages[self.config.rank];
        let out = self.engine.forward_range(
            &input,
            token,
            pos,
            req_id,
            stage.start_layer,
            stage.end_layer,
        )?;

        // Forward to the next stage, one connection per request.
        if self.config.rank + 1 < self.config.stages.len() {
            let next = &self.config.stages[self.config.rank + 1].peer_endpoint;
            let mut ep = novium_virt_rdma::TcpEndpoint::connect(next)?;
            ep.send(&encode_frame(req_id, out.len(), &out))?;
        }

        Ok(out)
    }

    /// Bind a framed TCP receiver on `config.listen` and spawn its accept loop.
    ///
    /// Each accepted connection is handled on its own thread. Frames are
    /// decoded and inserted into the shared [`mailbox`](PipelineEngine::mailbox)
    /// under their `req_id`; a single connection may carry one or several
    /// frames. Returns the actual bound port (useful with port `0`) and the
    /// accept-loop thread handle. The receiver never calls model compute.
    pub fn start_receiver(&mut self) -> Result<(u16, JoinHandle<()>)> {
        let listener = TcpListener::bind(&self.config.listen)?;
        let port = listener.local_addr()?.port();
        let mailbox = Arc::clone(&self.mailbox);

        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(mut stream) => {
                        let mailbox = Arc::clone(&mailbox);
                        thread::spawn(move || {
                            if let Err(e) = receive_into_mailbox(&mut stream, &mailbox) {
                                eprintln!(
                                    "[pipeline] receiver error from {}: {}",
                                    stream
                                        .peer_addr()
                                        .map(|a| a.to_string())
                                        .unwrap_or_else(|_| "<unknown>".into()),
                                    e
                                );
                            }
                        });
                    }
                    Err(e) => eprintln!("[pipeline] accept failed: {}", e),
                }
            }
        });

        Ok((port, handle))
    }
}

// ---------------------------------------------------------------------------
// In-process convenience
// ---------------------------------------------------------------------------

/// Run every stage sequentially in-process (no sockets), threading the hidden
/// vector from one stage to the next.
///
/// `stages[i]` is matched with `config.stages[i]`; the number of stages, the
/// half-open layer ranges and each stage's hidden dimension are validated, so
/// this doubles as a check that the partitioning math is sound. The caller is
/// responsible for embedding the first token into `hidden` and applying the
/// output head to the returned vector.
pub fn forward_pipeline(
    config: &PipelineConfig,
    stages: Vec<impl PipelineCompute>,
    hidden: &[f32],
    token: u32,
    pos: usize,
    req_id: u64,
) -> Result<Vec<f32>> {
    validate_config(config, stages.len())?;
    check_pos(config, pos)?;

    let mut x = hidden.to_vec();
    for (i, mut stage) in stages.into_iter().enumerate() {
        let sc = &config.stages[i];
        if x.len() != stage.dim() {
            bail!(
                "pipeline stage {} expected dim {}, got {}",
                i,
                stage.dim(),
                x.len()
            );
        }
        x = stage.forward_range(&x, token, pos, req_id, sc.start_layer, sc.end_layer)?;
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Encode `[req_id:u64][dim:u64][f32; dim]` (little-endian).
fn encode_frame(req_id: u64, dim: usize, hidden: &[f32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(FRAME_HEADER_LEN + hidden.len() * 4);
    buf.extend_from_slice(&req_id.to_le_bytes());
    buf.extend_from_slice(&(dim as u64).to_le_bytes());
    for &v in hidden {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

/// Decode a frame produced by [`encode_frame`].
fn decode_frame(frame: &[u8]) -> Result<(u64, usize, Vec<f32>)> {
    if frame.len() < FRAME_HEADER_LEN {
        bail!("pipeline frame too short: {} bytes", frame.len());
    }
    let req_id = u64::from_le_bytes(frame[0..8].try_into()?);
    let dim = u64::from_le_bytes(frame[8..16].try_into()?) as usize;
    let body = &frame[FRAME_HEADER_LEN..];
    if body.len() != dim.saturating_mul(4) {
        bail!(
            "pipeline frame length mismatch: dim {} expects {} bytes, got {}",
            dim,
            dim.saturating_mul(4),
            body.len()
        );
    }
    let values = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((req_id, dim, values))
}

/// Drain frames from one accepted connection into the mailbox until the peer
/// closes (or an error occurs). Each frame contributes one request's hidden
/// vector.
fn receive_into_mailbox(
    stream: &mut TcpStream,
    mailbox: &Arc<Mutex<HashMap<u64, Vec<f32>>>>,
) -> Result<()> {
    loop {
        let mut len_buf = [0u8; 8];
        if !read_exact_or_eof(stream, &mut len_buf)? {
            break; // clean disconnect between frames
        }
        let len = u64::from_le_bytes(len_buf) as usize;
        if len > MAX_TCP_FRAME_SIZE {
            bail!("pipeline frame too large: {} bytes", len);
        }
        let mut frame = vec![0u8; len];
        if !read_exact_or_eof(stream, &mut frame)? {
            bail!("pipeline connection closed mid-frame");
        }
        let (req_id, _dim, hidden) = decode_frame(&frame)?;
        mailbox
            .lock()
            .expect("pipeline mailbox poisoned")
            .insert(req_id, hidden);
    }
    Ok(())
}

/// Read `buf` exactly, or return `false` on a clean EOF before any byte was
/// read. A partial read followed by EOF is an error (truncated frame).
fn read_exact_or_eof(stream: &mut TcpStream, buf: &mut [u8]) -> Result<bool> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = stream.read(&mut buf[filled..])?;
        if n == 0 {
            if filled == 0 {
                return Ok(false);
            }
            bail!("connection closed mid-read");
        }
        filled += n;
    }
    Ok(true)
}

/// Block until the mailbox holds a hidden vector for `req_id`, then remove and
/// return it. Polls with a deadline so a missing peer cannot hang forever.
fn await_hidden(
    mailbox: &Arc<Mutex<HashMap<u64, Vec<f32>>>>,
    req_id: u64,
    timeout: Duration,
) -> Result<Vec<f32>> {
    let deadline = Instant::now() + timeout;
    loop {
        {
            let mut map = mailbox.lock().expect("pipeline mailbox poisoned");
            if let Some(hidden) = map.remove(&req_id) {
                return Ok(hidden);
            }
        }
        if Instant::now() >= deadline {
            bail!(
                "timed out waiting for pipeline activations for req_id {}",
                req_id
            );
        }
        thread::sleep(MAILBOX_POLL);
    }
}

/// Validate stage count, rank bounds, and that layer ranges are contiguous.
fn validate_config(config: &PipelineConfig, nstages: usize) -> Result<()> {
    if config.stages.is_empty() {
        bail!("pipeline config has no stages");
    }
    if nstages != config.stages.len() {
        bail!(
            "pipeline stage count mismatch: config has {}, got {}",
            config.stages.len(),
            nstages
        );
    }
    if config.rank >= config.stages.len() {
        bail!(
            "pipeline rank {} out of range for {} stages",
            config.rank,
            config.stages.len()
        );
    }
    for (i, s) in config.stages.iter().enumerate() {
        if s.end_layer <= s.start_layer {
            bail!(
                "pipeline stage {} has empty/inverted layer range [{}, {})",
                i,
                s.start_layer,
                s.end_layer
            );
        }
        if i > 0 && config.stages[i - 1].end_layer != s.start_layer {
            bail!(
                "pipeline stages {} and {} are not contiguous ({} -> {})",
                i - 1,
                i,
                config.stages[i - 1].end_layer,
                s.start_layer
            );
        }
    }
    Ok(())
}

fn check_pos(config: &PipelineConfig, pos: usize) -> Result<()> {
    if config.max_seq_len > 0 && pos >= config.max_seq_len {
        bail!(
            "pipeline position {} exceeds max_seq_len {}",
            pos,
            config.max_seq_len
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Mock stage: records the `(stage_id, start, end)` it was asked to run and
    /// adds the number of layers it "computed" to every hidden element, so the
    /// final vector proves the activations flowed through every stage in order.
    #[derive(Clone)]
    struct MockCompute {
        id: usize,
        dim: usize,
        seen: Arc<Mutex<Vec<(usize, usize, usize)>>>,
    }

    impl MockCompute {
        fn new(id: usize, dim: usize, seen: &Arc<Mutex<Vec<(usize, usize, usize)>>>) -> Self {
            Self {
                id,
                dim,
                seen: Arc::clone(seen),
            }
        }
    }

    impl PipelineCompute for MockCompute {
        fn forward_range(
            &mut self,
            hidden: &[f32],
            _token: u32,
            _pos: usize,
            _req_id: u64,
            start: usize,
            end: usize,
        ) -> Result<Vec<f32>> {
            self.seen.lock().unwrap().push((self.id, start, end));
            let delta = (end - start) as f32;
            Ok(hidden.iter().map(|v| v + delta).collect())
        }

        fn dim(&self) -> usize {
            self.dim
        }
    }

    fn config(ranges: &[(usize, usize)]) -> PipelineConfig {
        PipelineConfig {
            stages: ranges
                .iter()
                .map(|&(start, end)| StageConfig {
                    peer_endpoint: String::new(),
                    start_layer: start,
                    end_layer: end,
                })
                .collect(),
            rank: 0,
            listen: "127.0.0.1:0".to_string(),
            max_seq_len: 32,
        }
    }

    /// Three contiguous stages cover layers [0,8). Verify execution order,
    /// the exact ranges each stage saw, and the hidden shape/values.
    #[test]
    fn forward_pipeline_runs_stages_in_order_with_correct_ranges() {
        let cfg = config(&[(0, 2), (2, 5), (5, 8)]);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let stages: Vec<MockCompute> = (0..cfg.stages.len())
            .map(|i| MockCompute::new(i, 4, &seen))
            .collect();

        let out = forward_pipeline(&cfg, stages, &[0.0; 4], 1, 0, 7).unwrap();

        // 2 + 3 + 3 layers were applied, in pipeline order.
        assert_eq!(out, vec![8.0; 4]);
        let ranges = seen.lock().unwrap().clone();
        assert_eq!(ranges, vec![(0, 0, 2), (1, 2, 5), (2, 5, 8)]);
    }

    /// A single stage returns the input shifted by its layer count and does not
    /// touch the network (rank 0, last stage).
    #[test]
    fn run_stage_single_stage_needs_no_network() {
        let cfg = config(&[(3, 6)]);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mock = MockCompute::new(0, 3, &seen);
        let mut engine = PipelineEngine::new(mock, cfg);

        let out = engine.run_stage(&[1.0, 2.0, 3.0], 9, 4, 42).unwrap();

        assert_eq!(out, vec![4.0, 5.0, 6.0]);
        assert_eq!(*seen.lock().unwrap(), vec![(0, 3, 6)]);
    }

    /// A non-first stage ignores the caller's hidden and uses the frame placed
    /// in the mailbox by the receiver thread.
    #[test]
    fn run_stage_consumes_received_hidden_from_mailbox() {
        let mut cfg = config(&[(0, 2), (2, 4)]);
        cfg.rank = 1;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mock = MockCompute::new(1, 2, &seen);
        let mut engine = PipelineEngine::new(mock, cfg);
        engine.mailbox.lock().unwrap().insert(42, vec![10.0, 20.0]);

        // Caller hidden would yield [3, 4]; the mailbox value yields [12, 22].
        let out = engine.run_stage(&[1.0, 2.0], 9, 0, 42).unwrap();
        assert_eq!(out, vec![12.0, 22.0]);
        // Consumed: a second call for the same request must find an empty slot.
        assert!(engine.mailbox.lock().unwrap().is_empty());
    }

    /// Wire encode/decode round-trips, including the dim and req_id fields.
    #[test]
    fn frame_roundtrip() {
        let hidden = vec![1.5f32, -2.25, 3.0, 4.75];
        let frame = encode_frame(99, hidden.len(), &hidden);
        let (req_id, dim, got) = decode_frame(&frame).unwrap();
        assert_eq!(req_id, 99);
        assert_eq!(dim, 4);
        assert_eq!(got, hidden);

        // Malformed frames are rejected.
        assert!(decode_frame(&frame[..5]).is_err());
        assert!(decode_frame(&frame[..FRAME_HEADER_LEN + 3]).is_err());
    }

    /// Partition validation rejects gaps, inverted ranges and stage mismatches.
    #[test]
    fn validates_partitioning() {
        let bad = config(&[(0, 2), (3, 5)]); // gap between 2 and 3
        assert!(validate_config(&bad, bad.stages.len()).is_err());

        let inverted = config(&[(2, 2)]);
        assert!(validate_config(&inverted, inverted.stages.len()).is_err());

        let good = config(&[(0, 4)]);
        assert!(validate_config(&good, 2).is_err()); // count mismatch
        assert!(validate_config(&good, 1).is_ok());
    }
}
