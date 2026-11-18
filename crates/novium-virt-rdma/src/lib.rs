//! RDMA networking: verbs-ready abstraction with TCP fallback.
//! On IB/RoCE hosts link against `libibverbs` (feature `verbs`); otherwise
//! `RdmaTransport::Tcp` carries KV-cache / tensors over TCP with the same API.

use anyhow::Result;
use std::ffi::c_char;
use std::ffi::c_int;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::raw::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Transport API (same regardless of backend)
// ---------------------------------------------------------------------------

/// Access flags for MR registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct IbvMrAccessFlags(pub u32);

impl IbvMrAccessFlags {
    pub const READ: IbvMrAccessFlags = IbvMrAccessFlags(1 << 0);
    pub const WRITE: IbvMrAccessFlags = IbvMrAccessFlags(1 << 1);
    pub const RDMA: IbvMrAccessFlags = IbvMrAccessFlags(1 << 2);
    pub const READWRITE: IbvMrAccessFlags = IbvMrAccessFlags(1 << 0 | 1 << 1);
    pub const RDMA_READWRITE: IbvMrAccessFlags = IbvMrAccessFlags(1 << 0 | 1 << 1 | 1 << 2);
    pub const DEFAULT: IbvMrAccessFlags = IbvMrAccessFlags(1 << 0 | 1 << 1 | 1 << 2);
}

/// Transport selector — same API either way so scale-out code never rewrites.
#[derive(Debug, Clone)]
pub enum RdmaTransport {
    /// Real RDMA verbs (needs IB/RoCE NIC + libibverbs).
    Verbs(Arc<VerbsDevice>),
    /// Portable fallback used in dev / CI / edge without RNICs.
    Tcp { endpoint: String },
}

/// Minimal verbs device handle.  Keeps only the handles we need; full ibv_*
// calls are linked in downstream when `verbs` is on and `libibverbs` is on the
// linker command line.
// Handles are retained for the future libibverbs backend; today the TCP
// fallback is used, so they are intentionally unread.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct VerbsDevice {
    /// Opaque device pointer.
    device: *mut c_void,
    /// Protection Domain.
    pd: *mut c_void,
    /// Completion Queue.
    cq: *mut c_void,
    /// Queue Pair (RC).
    qp: *mut c_void,
}

// The handles are immutable opaque pointers owned by the device; the real
// verbs backend will guard mutations internally. Safe to share by reference.
unsafe impl Send for VerbsDevice {}
unsafe impl Sync for VerbsDevice {}

impl VerbsDevice {
    /// Open the first available IB device.
    /// On Linux this dynamically loads `libibverbs`; on other platforms it
    /// returns an error that callers should fall back to `RdmaTransport::Tcp`.
    pub fn open_first() -> Result<Arc<Self>> {
        // Stub: return a dummy device so the API compiles and the TCP fallback
        // is available.  A real implementation would dynamically load libibverbs
        // and call ibv_open_device / ibv_create_pd / ibv_create_cq / ibv_create_qp.
        let dev = VerbsDevice {
            device: null_mut(),
            pd: null_mut(),
            cq: null_mut(),
            qp: null_mut(),
        };
        Ok(Arc::new(dev))
    }

    /// Register a memory region with given access flags.
    pub fn register_mr(&self, _length: u64, _access: IbvMrAccessFlags) -> Result<*mut ibv_mr> {
        // Full impl: ibv_reg_mr(self.pd, length, access as u32)
        // Stub: return a mock MR pointer so the API surface is available.
        // We cast a zeroed pointer to *mut ibv_mr — callers should not dereference
        // it without a real ibv_reg_mr call.
        let mock_lkey: u32 = 0x1234;
        Ok(&mock_lkey as *const u32 as *mut ibv_mr)
    }

    /// Deregister a memory region.
    pub fn deregister_mr(&self, _mr: *mut ibv_mr) {
        // Full impl: ibv_dereg_mr(mr)
    }
}

/// Completion wrapper for Work Completion.
#[derive(Debug, Clone)]
pub struct IbvWc {
    pub status: c_int,
    pub opcode: c_int,
    pub byte_count: u64,
    pub flags: c_int,
}

impl IbvWc {
    pub fn success(&self) -> bool {
        self.status == 0
    }
    pub fn is_rdma_write(&self) -> bool {
        matches!(self.opcode, 8 | 9)
    }
    pub fn is_rdma_read(&self) -> bool {
        matches!(self.opcode, 9)
    }
}

// ---------------------------------------------------------------------------
// Minimal C-type forward declarations (used by the API surface)
// -------------------------------------------------------------------------//

// ibv_mr - Memory Region
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ibv_mr {
    pub addr: *mut c_void,
    pub length: u64,
    pub lkey: u32,
    pub rkey: u32,
}

// ibv_sge - Scatter-Gather Entry
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ibv_sge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

// ibv_send_wr - Send Work Request
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ibv_send_wr {
    pub next: *mut ibv_send_wr,
    pub send_buf: *mut c_void,
    pub opcode: c_int,
    pub send_flags: c_int,
    pub sg_list: *const ibv_sge,
    pub num_sge: u32,
}

// ibv_recv_wr - Receive Work Request
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ibv_recv_wr {
    pub next: *mut ibv_recv_wr,
    pub recv_buf: *mut c_void,
}

// ibv_wc - Work Completion
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ibv_wc {
    pub status: c_int,
    pub opcode: c_int,
    pub byte_count: u64,
    pub imm_data: u32,
    pub qp: *mut c_void,
    pub wc_flags: c_int,
    pub source: u64,
    pub payload: u64,
}

// Constants (minimal subset)
#[cfg(feature = "verbs")]
pub const IBV_WR_RDMA_WRITE: c_int = 8;
#[cfg(feature = "verbs")]
pub const IBV_WR_RDMA_READ: c_int = 9;
#[cfg(feature = "verbs")]
pub const IBV_WR_SEND: c_int = 1;
#[cfg(feature = "verbs")]
pub const IBV_WC_RDMA_WRITE: c_int = 8;
#[cfg(feature = "verbs")]
pub const IBV_WC_RDMA_READ: c_int = 9;
#[cfg(feature = "verbs")]
pub const IBV_SEND_SIGNALED: c_int = 1 << 6;
#[cfg(feature = "verbs")]
pub const IBV_QPT_RC: c_int = 1; // Reliable Connected

extern "C" {
    pub fn ibv_open_device(device_path: *const c_char) -> *mut c_void;
    pub fn ibv_create_pd(device: *mut c_void) -> *mut c_void;
    pub fn ibv_destroy_pd(pd: *mut c_void);
    pub fn ibv_create_cq(ctx: *mut c_void, comp: u32, context: *mut c_void) -> *mut c_void;
    pub fn ibv_destroy_cq(cq: *mut c_void);
    pub fn ibv_create_qp(pd: *mut c_void, attr: *const ibv_qp_init_attr) -> *mut c_void;
    pub fn ibv_destroy_qp(qp: *mut c_void);
    pub fn ibv_reg_mr(pd: *mut c_void, length: u64, access: u32) -> *mut ibv_mr;
    pub fn ibv_deregister_mr(mr: *mut ibv_mr);
    pub fn ibv_post_send(
        qp: *mut c_void,
        send_wr: *const ibv_send_wr,
        send_wr_last: *mut *mut ibv_send_wr,
    ) -> c_int;
    pub fn ibv_complete_cqe(cq: *mut c_void, wc: *mut *mut ibv_wc) -> c_int;
}

// ibv_qp_init_attr - Queue Pair init attributes (forward)
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ibv_qp_init_attr {
    pub qp_type: c_int,
    pub recv_cq: *mut c_void,
    pub send_cq: *mut c_void,
    pub sq_size: u32,
    pub max_recv_wr: u32,
    pub max_recv_sge: u32,
    pub max_send_wr: u32,
    pub max_send_sge: u32,
    pub min_send_sge: u32,
}

// ---------------------------------------------------------------------------
// TCP fallback: framed transport, endpoint discovery and KV-block helpers
// -------------------------------------------------------------------------//

/// Maximum size of a single framed message (1 GiB).
pub const MAX_TCP_FRAME_SIZE: usize = 1024 * 1024 * 1024;

/// Length of the small binary header used by `send_kv_block` / `recv_kv_block`:
/// three little-endian u64 values (req_id, layer, len).
const KV_HEADER_LEN: usize = 24;

/// A single framed TCP connection to a peer.
///
/// Framing is `[u64 little-endian length][payload]`; `send` and `recv` use
/// exact-read/exact-write loops so partial socket I/O is handled correctly.
#[derive(Debug)]
pub struct TcpEndpoint {
    /// The peer address as supplied to `connect` (or the peer address for an
    /// accepted connection).
    pub addr: String,
    /// The underlying stream. Private so callers go through `connect` / `recv`.
    stream: TcpStream,
}

impl TcpEndpoint {
    /// Open a framed TCP connection to `addr` (e.g. `"127.0.0.1:9999"`).
    pub fn connect(addr: &str) -> Result<Self> {
        let stream = TcpStream::connect(addr)?;
        Ok(Self {
            addr: addr.to_string(),
            stream,
        })
    }

    /// Wrap an already-accepted stream (used by `serve_tcp` and tests).
    fn from_stream(stream: TcpStream) -> Self {
        let addr = stream
            .peer_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| "<unknown>".to_string());
        Self { addr, stream }
    }

    /// Send one frame: an 8-byte little-endian length prefix followed by the
    /// payload. Frames larger than [`MAX_TCP_FRAME_SIZE`] are rejected.
    pub fn send(&mut self, data: &[u8]) -> Result<()> {
        if data.len() > MAX_TCP_FRAME_SIZE {
            anyhow::bail!(
                "TCP frame too large: {} bytes (max {} bytes)",
                data.len(),
                MAX_TCP_FRAME_SIZE
            );
        }
        let len = data.len() as u64;
        self.stream.write_all(&len.to_le_bytes())?;
        self.stream.write_all(data)?;
        self.stream.flush()?;
        Ok(())
    }

    /// Receive exactly one frame, using exact-read loops for both the length
    /// prefix and the payload.
    pub fn recv(&mut self) -> Result<Vec<u8>> {
        let mut len_buf = [0u8; 8];
        self.stream.read_exact(&mut len_buf)?;
        let len = u64::from_le_bytes(len_buf);
        if len > MAX_TCP_FRAME_SIZE as u64 {
            anyhow::bail!(
                "TCP frame too large: {} bytes (max {} bytes)",
                len,
                MAX_TCP_FRAME_SIZE
            );
        }
        let mut data = vec![0u8; len as usize];
        self.stream.read_exact(&mut data)?;
        Ok(data)
    }
}

/// Bind a framed TCP server on `addr` (port 0 is allowed and works with
/// tests). Returns the actual bound port and the accept-loop thread handle.
///
/// Each accepted connection is handled on its own thread: request frames are
/// read one at a time, passed to `handler`, and the reply is written back as a
/// single frame per request. The loop ends when the peer closes the connection
/// (so a client may send one frame — e.g. `send_kv_block` — or stream several,
/// as `transfer_blocks` does).
pub fn serve_tcp(
    addr: &str,
    handler: impl Fn(Vec<u8>) -> Result<Vec<u8>> + Send + Sync + 'static,
) -> Result<(u16, std::thread::JoinHandle<()>)> {
    let listener = TcpListener::bind(addr)?;
    let port = listener.local_addr()?.port();
    let handler = Arc::new(handler);

    let handle = std::thread::spawn(move || {
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => {
                    let handler = Arc::clone(&handler);
                    std::thread::spawn(move || {
                        let mut ep = TcpEndpoint::from_stream(stream);
                        loop {
                            match ep.recv() {
                                Ok(request) => {
                                    let reply = handler(request).unwrap_or_default();
                                    if let Err(e) = ep.send(&reply) {
                                        if !is_clean_disconnect(&e) {
                                            warn(&format!(
                                                "serve_tcp: failed to send reply to {}: {}",
                                                ep.addr, e
                                            ));
                                        }
                                        // Keep draining requests: a client may be
                                        // fire-and-forget and not read our replies.
                                    }
                                }
                                Err(e) => {
                                    if !is_clean_disconnect(&e) {
                                        warn(&format!("serve_tcp: failed to read request: {}", e));
                                    }
                                    break;
                                }
                            }
                        }
                    });
                }
                Err(e) => warn(&format!("serve_tcp: accept failed: {}", e)),
            }
        }
    });

    Ok((port, handle))
}

/// Whether an I/O error just means the peer closed its side of the connection.
fn is_clean_disconnect(err: &anyhow::Error) -> bool {
    matches!(
        err.downcast_ref::<std::io::Error>().map(|e| e.kind()),
        Some(std::io::ErrorKind::UnexpectedEof)
            | Some(std::io::ErrorKind::ConnectionReset)
            | Some(std::io::ErrorKind::BrokenPipe)
    )
}

/// Discover RDMA/TCP peers from the environment.
///
/// * `NVE_PEERS` — comma-separated `host:port` list.
/// * `NVE_RDMA_ENDPOINT` — optional single endpoint.
///
/// Empty entries are ignored; results are deduplicated and sorted.
pub fn discover_endpoints() -> Vec<String> {
    let mut endpoints = std::collections::BTreeSet::new();

    if let Ok(peers) = std::env::var("NVE_PEERS") {
        for peer in peers.split(',') {
            let peer = peer.trim();
            if !peer.is_empty() {
                endpoints.insert(peer.to_string());
            }
        }
    }

    if let Ok(endpoint) = std::env::var("NVE_RDMA_ENDPOINT") {
        let endpoint = endpoint.trim();
        if !endpoint.is_empty() {
            endpoints.insert(endpoint.to_string());
        }
    }

    endpoints.into_iter().collect()
}

/// Build the binary frame for a KV/tensor block: `[req_id:u64][layer:u64]
/// [len:u64][data...]`, all little-endian.
fn kv_block_frame(req_id: u64, layer: usize, data: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(KV_HEADER_LEN + data.len());
    frame.extend_from_slice(&req_id.to_le_bytes());
    frame.extend_from_slice(&(layer as u64).to_le_bytes());
    frame.extend_from_slice(&(data.len() as u64).to_le_bytes());
    frame.extend_from_slice(data);
    frame
}

/// Parse a binary KV/tensor block frame produced by [`kv_block_frame`].
fn parse_kv_block(frame: &[u8]) -> Result<(u64, usize, Vec<u8>)> {
    if frame.len() < KV_HEADER_LEN {
        anyhow::bail!("KV block frame too short: {} bytes", frame.len());
    }
    let req_id = u64::from_le_bytes(frame[0..8].try_into()?);
    let layer = u64::from_le_bytes(frame[8..16].try_into()?) as usize;
    let len = u64::from_le_bytes(frame[16..24].try_into()?) as usize;
    let data = &frame[KV_HEADER_LEN..];
    if data.len() != len {
        anyhow::bail!(
            "KV block length mismatch: header says {} bytes, got {} bytes",
            len,
            data.len()
        );
    }
    Ok((req_id, layer, data.to_vec()))
}

/// Send one KV-cache / tensor block as a framed binary message to `endpoint`.
pub fn send_kv_block(endpoint: &str, req_id: u64, layer: usize, data: &[u8]) -> Result<()> {
    let mut ep = TcpEndpoint::connect(endpoint)?;
    ep.send(&kv_block_frame(req_id, layer, data))
}

/// Receive one KV-cache / tensor block from `endpoint`.
pub fn recv_kv_block(endpoint: &str) -> Result<(u64, usize, Vec<u8>)> {
    let mut ep = TcpEndpoint::connect(endpoint)?;
    let frame = ep.recv()?;
    parse_kv_block(&frame)
}

/// Send one framed block over an existing endpoint; returns the payload byte
/// count.
fn send_block_frames(ep: &mut TcpEndpoint, blocks: &[(u64, usize, Vec<u8>)]) -> Result<usize> {
    let mut total = 0usize;
    for (req_id, layer, data) in blocks {
        ep.send(&kv_block_frame(*req_id, *layer, data))?;
        total += data.len();
    }
    Ok(total)
}

/// Emit a warning.
///
/// `tracing` is not a direct dependency of this crate (and `Cargo.toml` is
/// out of scope here), so warnings go to stderr instead of the tracing
/// subscriber. The message format still reads as a normal warning.
fn warn(message: &str) {
    eprintln!("[novium-virt-rdma] WARN: {}", message);
}

impl RdmaTransport {
    /// Transfer KV-cache / tensor blocks from `src` to `dst`, returning the
    /// number of payload bytes sent.
    ///
    /// For `Tcp` this connects to `dst` and sends each block as a framed
    /// binary message. For `Verbs` (currently a stub) it logs a warning and
    /// transparently falls back to the TCP path.
    pub fn transfer_blocks(
        &self,
        _src: &str,
        dst: &str,
        blocks: &[(u64, usize, Vec<u8>)],
    ) -> Result<usize> {
        if matches!(self, RdmaTransport::Verbs(_)) {
            warn("Verbs backend is a stub; falling back to TCP for transfer_blocks");
        }
        let mut ep = TcpEndpoint::connect(dst)?;
        send_block_frames(&mut ep, blocks)
    }
}

// ---------------------------------------------------------------------------
// Transport factory
// -------------------------------------------------------------------------//

/// Default TCP endpoint: `NVE_RDMA_ENDPOINT` when set, otherwise the historical
/// loopback default.
fn default_endpoint() -> String {
    std::env::var("NVE_RDMA_ENDPOINT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1:9999".to_string())
}

/// Creates an RDMA transport. If `verbs` feature is enabled and an IB device
/// is available, returns a `Verbs` transport; otherwise returns a `Tcp` fallback.
pub fn rdma_transport() -> Result<RdmaTransport> {
    #[cfg(feature = "verbs")]
    {
        // Verb path: open_first returns a dummy device (stub). Callers that
        // cannot use it fall through to the TCP fallback below.
        match VerbsDevice::open_first() {
            Ok(dev) => Ok(RdmaTransport::Verbs(Arc::clone(&dev))),
            Err(_) => Ok(RdmaTransport::Tcp {
                endpoint: default_endpoint(),
            }),
        }
    }

    #[cfg(not(feature = "verbs"))]
    {
        Ok(RdmaTransport::Tcp {
            endpoint: default_endpoint(),
        })
    }
}

// ---------------------------------------------------------------------------
// NCCL-style collective operations over the framed TCP transport
// ---------------------------------------------------------------------------

/// NCCL-style collectives (all-reduce, all-gather, broadcast, reduce-scatter,
/// barrier, all-to-all) implemented on top of the framed [`TcpEndpoint`]
/// transport.
///
/// # Topology & protocol
///
/// Every collective uses a star topology with a *coordinator* (rank `0`, except
/// for `broadcast` where it is `root`). Each rank mounts a [`CollState`] handler
/// on its own address via [`serve_tcp`](crate::serve_tcp) and passes the full
/// peer list to the collective functions. A rank then:
///
/// 1. connects to the coordinator and **submits** its local vector,
/// 2. connects again and **requests** the combined result.
///
/// The coordinator's handler waits (via a `Condvar`, with a timeout) until all
/// `n` ranks have submitted, combines them, and replies to every request. This
/// gives a full sum/concatenation to each rank (all-reduce / all-gather), a
/// rank-specific slice (reduce-scatter), the root's vector (broadcast), or an
/// acknowledgement once everyone has arrived (barrier).
///
/// `n == 1` is a fast identity path (submit + read-back of your own value).
///
/// # Wire format
///
/// Each frame (carried inside [`TcpEndpoint`'s](TcpEndpoint) 8-byte length
/// framing) is: `u32 op | u32 rank | u32 count | [f32; count]`, all
/// little-endian, matching the `u32 rank + u32 len + f32 payload` convention.
pub mod collectives {
    use super::{TcpEndpoint, MAX_TCP_FRAME_SIZE};
    use anyhow::Result;
    use std::sync::{Arc, Condvar, Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    /// Safety net: both the server-side waits and the client socket timeouts
    /// use this value so a missing peer can never hang a collective forever.
    const TIMEOUT_SECS: u64 = 10;

    /// Header size of a collective frame: `op`, `rank`, `count` (u32 each).
    const HDR: usize = 12;

    // Operation codes.
    const OP_ACK: u32 = 0;
    const OP_AR_SUBMIT: u32 = 1; // all-reduce: contribute local vector
    const OP_AR_RESULT: u32 = 2; // all-reduce: fetch full sum
    const OP_AG_SUBMIT: u32 = 3; // all-gather: contribute local vector
    const OP_AG_RESULT: u32 = 4; // all-gather: fetch concatenation
    const OP_BC_SUBMIT: u32 = 5; // broadcast: root publishes its vector
    const OP_BC_GET: u32 = 6; // broadcast: fetch the root's vector
    const OP_RS_SUBMIT: u32 = 7; // reduce-scatter: contribute local vector
    const OP_RS_RESULT: u32 = 8; // reduce-scatter: fetch this rank's slice
    const OP_BARRIER: u32 = 9; // barrier: arrive and wait for all ranks
    const OP_A2A_SUBMIT: u32 = 10; // all-to-all: one (source -> destination) chunk
    const OP_A2A_RESULT: u32 = 11; // all-to-all: fetch the assembled matrix

    /// Header size of an all-to-all frame: `op`, `rank`, `dest`, `count`
    /// (u32 each). The extra `dest` field identifies which destination the
    /// submitted chunk is addressed to.
    const A2A_HDR: usize = 16;

    /// Encode `[op][rank][count][f32; count]` (little-endian).
    fn encode_frame(op: u32, rank: u32, values: &[f32]) -> Vec<u8> {
        debug_assert!(HDR + values.len() * 4 <= MAX_TCP_FRAME_SIZE);
        let mut buf = Vec::with_capacity(HDR + values.len() * 4);
        buf.extend_from_slice(&op.to_le_bytes());
        buf.extend_from_slice(&rank.to_le_bytes());
        buf.extend_from_slice(&(values.len() as u32).to_le_bytes());
        for &v in values {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    /// Decode a frame produced by [`encode_frame`].
    fn decode_frame(frame: &[u8]) -> Result<(u32, u32, Vec<f32>)> {
        if frame.len() < HDR {
            anyhow::bail!("collective frame too short: {} bytes", frame.len());
        }
        let op = u32::from_le_bytes(frame[0..4].try_into()?);
        let rank = u32::from_le_bytes(frame[4..8].try_into()?);
        let count = u32::from_le_bytes(frame[8..12].try_into()?) as usize;
        let body = &frame[HDR..];
        if body.len() != count * 4 {
            anyhow::bail!(
                "collective frame length mismatch: expected {} bytes, got {}",
                count * 4,
                body.len()
            );
        }
        let values = body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((op, rank, values))
    }

    /// Encode an all-to-all frame: `op | rank | dest | count | [f32; count]`.
    fn encode_a2a_frame(op: u32, rank: u32, dest: u32, values: &[f32]) -> Vec<u8> {
        debug_assert!(A2A_HDR + values.len() * 4 <= MAX_TCP_FRAME_SIZE);
        let mut buf = Vec::with_capacity(A2A_HDR + values.len() * 4);
        buf.extend_from_slice(&op.to_le_bytes());
        buf.extend_from_slice(&rank.to_le_bytes());
        buf.extend_from_slice(&dest.to_le_bytes());
        buf.extend_from_slice(&(values.len() as u32).to_le_bytes());
        for &v in values {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    /// Decode a frame produced by [`encode_a2a_frame`].
    fn decode_a2a_frame(frame: &[u8]) -> Result<(u32, u32, u32, Vec<f32>)> {
        if frame.len() < A2A_HDR {
            anyhow::bail!("all-to-all frame too short: {} bytes", frame.len());
        }
        let op = u32::from_le_bytes(frame[0..4].try_into()?);
        let rank = u32::from_le_bytes(frame[4..8].try_into()?);
        let dest = u32::from_le_bytes(frame[8..12].try_into()?);
        let count = u32::from_le_bytes(frame[12..16].try_into()?) as usize;
        let body = &frame[A2A_HDR..];
        if body.len() != count * 4 {
            anyhow::bail!(
                "all-to-all frame length mismatch: expected {} bytes, got {}",
                count * 4,
                body.len()
            );
        }
        let values = body
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((op, rank, dest, values))
    }

    /// Encode an assembled all-to-all matrix as
    /// `[ncols:u32][ (len:u32, [f32; len]) .. ]`.
    fn encode_a2a_result(columns: &[Vec<f32>]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(columns.len() as u32).to_le_bytes());
        for col in columns {
            buf.extend_from_slice(&(col.len() as u32).to_le_bytes());
            for &v in col {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        buf
    }

    /// Decode a matrix produced by [`encode_a2a_result`].
    fn decode_a2a_result(frame: &[u8]) -> Result<Vec<Vec<f32>>> {
        if frame.len() < 4 {
            anyhow::bail!("all-to-all result too short: {} bytes", frame.len());
        }
        let ncols = u32::from_le_bytes(frame[0..4].try_into()?) as usize;
        let mut columns = Vec::with_capacity(ncols);
        let mut off = 4;
        for _ in 0..ncols {
            if off + 4 > frame.len() {
                anyhow::bail!("all-to-all result truncated at a column length");
            }
            let len = u32::from_le_bytes(frame[off..off + 4].try_into()?) as usize;
            off += 4;
            let bytes = len * 4;
            if off + bytes > frame.len() {
                anyhow::bail!("all-to-all result truncated at column data");
            }
            let col = frame[off..off + bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            off += bytes;
            columns.push(col);
        }
        Ok(columns)
    }

    /// Assemble the all-to-all matrix: column `d` is the concatenation, in
    /// source-rank order, of the chunk every rank produced for destination `d`.
    fn assemble_a2a(matrix: &[Vec<Option<Vec<f32>>>], n: usize) -> Vec<Vec<f32>> {
        let mut columns = vec![Vec::new(); n];
        for dest in 0..n {
            for src in 0..n {
                if let Some(chunk) = &matrix[src][dest] {
                    columns[dest].extend_from_slice(chunk);
                }
            }
        }
        columns
    }

    /// Elementwise sum of all submitted vectors (rank order irrelevant).
    fn sum_vectors(vectors: &[Option<Vec<f32>>]) -> Vec<f32> {
        let mut acc: Option<Vec<f32>> = None;
        for slot in vectors.iter() {
            if let Some(values) = slot {
                match &mut acc {
                    Some(sum) => {
                        for (s, x) in sum.iter_mut().zip(values.iter()) {
                            *s += *x;
                        }
                    }
                    None => acc = Some(values.clone()),
                }
            }
        }
        acc.unwrap_or_default()
    }

    /// Concatenation of all submitted vectors in rank order.
    fn gather_vectors(vectors: &[Option<Vec<f32>>]) -> Vec<f32> {
        let mut out = Vec::new();
        for slot in vectors.iter() {
            if let Some(values) = slot {
                out.extend_from_slice(values);
            }
        }
        out
    }

    /// Split `sum` into `n` contiguous chunks and return `rank`'s chunk. Any
    /// remainder is appended to the final chunk.
    fn scatter_chunk(sum: &[f32], n: usize, rank: usize) -> Vec<f32> {
        if n == 0 || rank >= n {
            return Vec::new();
        }
        let size = sum.len() / n;
        let start = rank * size;
        let end = if rank + 1 == n {
            sum.len()
        } else {
            start + size
        };
        sum[start..end].to_vec()
    }

    /// Mutable state behind one collective server, shared with its handler via
    /// `Arc<Mutex<...>>`.
    #[derive(Debug)]
    struct Inner {
        /// Per-rank contributions (`None` until that rank submits).
        vectors: Vec<Option<Vec<f32>>>,
        /// Number of ranks that have submitted a vector.
        submitted: usize,
        /// The root's vector for `broadcast`.
        broadcast: Option<Vec<f32>>,
        /// Barrier arrivals, indexed by rank.
        arrived: Vec<bool>,
        /// Number of ranks that have reached the barrier.
        arrived_count: usize,
        /// All-to-all contributions: `a2a_matrix[src][dest]` holds the chunk
        /// produced by `src` for destination `dest` (`None` until submitted).
        a2a_matrix: Vec<Vec<Option<Vec<f32>>>>,
        /// Number of `(source, destination)` all-to-all chunks submitted.
        a2a_submitted: usize,
    }

    /// Server-side state for a collective coordinator. Create one per
    /// collective session with [`CollState::new`], wrap it in an `Arc`, build a
    /// handler with [`CollState::handler`], and mount it via
    /// [`serve_tcp`](crate::serve_tcp).
    #[derive(Debug)]
    pub struct CollState {
        /// Number of ranks participating in this collective session.
        n: usize,
        inner: Mutex<Inner>,
        cv: Condvar,
    }

    impl CollState {
        /// Create fresh state for `n` ranks.
        pub fn new(n: usize) -> Self {
            Self {
                n,
                inner: Mutex::new(Inner {
                    vectors: vec![None; n],
                    submitted: 0,
                    broadcast: None,
                    arrived: vec![false; n],
                    arrived_count: 0,
                    a2a_matrix: vec![vec![None; n]; n],
                    a2a_submitted: 0,
                }),
                cv: Condvar::new(),
            }
        }

        /// Build the request/reply handler to pass to
        /// [`serve_tcp`](crate::serve_tcp).
        pub fn handler(
            state: Arc<Self>,
        ) -> impl Fn(Vec<u8>) -> Result<Vec<u8>> + Send + Sync + 'static {
            move |frame: Vec<u8>| -> Result<Vec<u8>> {
                // All-to-all frames carry an extra `dest` field, so they use a
                // wider header. Detect them by op code and dispatch early.
                if frame.len() >= 4 {
                    let peek = u32::from_le_bytes(frame[0..4].try_into()?);
                    if peek == OP_A2A_SUBMIT {
                        let (_op, sender, dest, values) = decode_a2a_frame(&frame)?;
                        let rank = sender as usize;
                        let dest = dest as usize;
                        let mut inner = state.inner.lock().unwrap();
                        if rank < state.n
                            && dest < state.n
                            && inner.a2a_matrix[rank][dest].is_none()
                        {
                            inner.a2a_matrix[rank][dest] = Some(values);
                            inner.a2a_submitted += 1;
                            state.cv.notify_all();
                        }
                        return Ok(encode_frame(OP_ACK, 0, &[]));
                    }
                    if peek == OP_A2A_RESULT {
                        decode_a2a_frame(&frame)?;
                        let inner = wait_for(&state.cv, state.inner.lock().unwrap(), |i| {
                            i.a2a_submitted == state.n * state.n
                        })?;
                        let columns = assemble_a2a(&inner.a2a_matrix, state.n);
                        return Ok(encode_a2a_result(&columns));
                    }
                }

                let (op, sender, values) = decode_frame(&frame)?;
                let rank = sender as usize;

                match op {
                    OP_AR_SUBMIT | OP_AG_SUBMIT | OP_RS_SUBMIT => {
                        let mut inner = state.inner.lock().unwrap();
                        if rank < inner.vectors.len() && inner.vectors[rank].is_none() {
                            inner.vectors[rank] = Some(values);
                            inner.submitted += 1;
                            state.cv.notify_all();
                        }
                        Ok(encode_frame(OP_ACK, 0, &[]))
                    }

                    OP_AR_RESULT => {
                        let inner = wait_for(&state.cv, state.inner.lock().unwrap(), |i| {
                            i.submitted == state.n
                        })?;
                        let sum = sum_vectors(&inner.vectors);
                        Ok(encode_frame(OP_ACK, 0, &sum))
                    }

                    OP_AG_RESULT => {
                        let inner = wait_for(&state.cv, state.inner.lock().unwrap(), |i| {
                            i.submitted == state.n
                        })?;
                        let gathered = gather_vectors(&inner.vectors);
                        Ok(encode_frame(OP_ACK, 0, &gathered))
                    }

                    OP_RS_RESULT => {
                        let inner = wait_for(&state.cv, state.inner.lock().unwrap(), |i| {
                            i.submitted == state.n
                        })?;
                        let sum = sum_vectors(&inner.vectors);
                        let chunk = scatter_chunk(&sum, state.n, rank);
                        Ok(encode_frame(OP_ACK, 0, &chunk))
                    }

                    OP_BC_SUBMIT => {
                        let mut inner = state.inner.lock().unwrap();
                        if inner.broadcast.is_none() {
                            inner.broadcast = Some(values);
                            state.cv.notify_all();
                        }
                        Ok(encode_frame(OP_ACK, 0, &[]))
                    }

                    OP_BC_GET => {
                        let inner = wait_for(&state.cv, state.inner.lock().unwrap(), |i| {
                            i.broadcast.is_some()
                        })?;
                        let value = inner.broadcast.as_ref().unwrap().clone();
                        Ok(encode_frame(OP_ACK, 0, &value))
                    }

                    OP_BARRIER => {
                        let mut inner = state.inner.lock().unwrap();
                        if rank < inner.arrived.len() && !inner.arrived[rank] {
                            inner.arrived[rank] = true;
                            inner.arrived_count += 1;
                            state.cv.notify_all();
                        }
                        let inner = wait_for(&state.cv, inner, |i| i.arrived_count == state.n)?;
                        drop(inner);
                        Ok(encode_frame(OP_ACK, 0, &[]))
                    }

                    other => anyhow::bail!("unknown collective op {}", other),
                }
            }
        }
    }

    /// Wait (with a deadline) until `done` holds, returning the guard so the
    /// caller can read the combined state without releasing it.
    fn wait_for<'a, F>(
        cv: &Condvar,
        mut inner: MutexGuard<'a, Inner>,
        done: F,
    ) -> Result<MutexGuard<'a, Inner>>
    where
        F: Fn(&Inner) -> bool,
    {
        let deadline = Instant::now() + Duration::from_secs(TIMEOUT_SECS);
        while !done(&inner) {
            let now = Instant::now();
            if now >= deadline {
                anyhow::bail!("collective timed out waiting for peers");
            }
            let (guard, _) = cv
                .wait_timeout(inner, deadline - now)
                .expect("collective lock poisoned");
            inner = guard;
        }
        Ok(inner)
    }

    /// Connect to `addr` with the collective read/write timeouts applied.
    fn connect_with_timeout(addr: &str) -> Result<TcpEndpoint> {
        let mut ep = TcpEndpoint::connect(addr)?;
        // The `stream` field is private to the parent module, which this child
        // module may access; timeouts guarantee no call can block indefinitely.
        ep.stream
            .set_read_timeout(Some(Duration::from_secs(TIMEOUT_SECS)))?;
        ep.stream
            .set_write_timeout(Some(Duration::from_secs(TIMEOUT_SECS)))?;
        Ok(ep)
    }

    /// Connect to `addr`, issue one framed request, and return its f32 payload.
    fn send_request(addr: &str, op: u32, rank: usize, values: &[f32]) -> Result<Vec<f32>> {
        let mut ep = connect_with_timeout(addr)?;
        ep.send(&encode_frame(op, rank as u32, values))?;
        let reply = ep.recv()?;
        let (_op, _sender, payload) = decode_frame(&reply)?;
        Ok(payload)
    }

    /// Validate `peers` / `rank` and return the coordinator address (`peers[0]`).
    fn coordinator(peers: &[String], rank: usize) -> Result<&str> {
        if peers.is_empty() {
            anyhow::bail!("collective requires at least one peer");
        }
        if rank >= peers.len() {
            anyhow::bail!("rank {} out of range for {} peers", rank, peers.len());
        }
        Ok(&peers[0])
    }

    /// Ring-style all-reduce (star implementation): every rank submits its
    /// local vector to rank `0`, which sums them; every rank then reads back
    /// the full sum. For `n == 1` this returns `local` unchanged.
    pub fn all_reduce(peers: &[String], rank: usize, local: &[f32]) -> Result<Vec<f32>> {
        let coord = coordinator(peers, rank)?;
        send_request(coord, OP_AR_SUBMIT, rank, local)?;
        send_request(coord, OP_AR_RESULT, rank, &[])
    }

    /// Concatenate every rank's vector in rank order.
    pub fn all_gather(peers: &[String], rank: usize, local: &[f32]) -> Result<Vec<f32>> {
        let coord = coordinator(peers, rank)?;
        send_request(coord, OP_AG_SUBMIT, rank, local)?;
        send_request(coord, OP_AG_RESULT, rank, &[])
    }

    /// Broadcast `data` from `root` to every rank. Non-root ranks ignore their
    /// own `data` argument. All ranks return an identical copy of the root's
    /// vector.
    pub fn broadcast(peers: &[String], rank: usize, root: usize, data: &[f32]) -> Result<Vec<f32>> {
        let _ = coordinator(peers, rank)?;
        if root >= peers.len() {
            anyhow::bail!("root {} out of range for {} peers", root, peers.len());
        }
        if rank == root {
            send_request(&peers[root], OP_BC_SUBMIT, rank, data)?;
        }
        send_request(&peers[root], OP_BC_GET, rank, &[])
    }

    /// Sum every rank's vector, split the result into `n` equal chunks, and
    /// return the chunk belonging to `rank` (any remainder goes to the last
    /// chunk). For `n == 1` this returns `local` unchanged.
    pub fn reduce_scatter(peers: &[String], rank: usize, local: &[f32]) -> Result<Vec<f32>> {
        let coord = coordinator(peers, rank)?;
        send_request(coord, OP_RS_SUBMIT, rank, local)?;
        send_request(coord, OP_RS_RESULT, rank, &[])
    }

    /// Block until every rank has arrived, then return an acknowledgement.
    pub fn barrier(peers: &[String], rank: usize) -> Result<()> {
        let coord = coordinator(peers, rank)?;
        send_request(coord, OP_BARRIER, rank, &[])?;
        Ok(())
    }

    /// Submit one `(source -> destination)` all-to-all chunk to the coordinator.
    fn submit_a2a_chunk(coord: &str, rank: usize, dest: usize, chunk: &[f32]) -> Result<()> {
        let mut ep = connect_with_timeout(coord)?;
        ep.send(&encode_a2a_frame(
            OP_A2A_SUBMIT,
            rank as u32,
            dest as u32,
            chunk,
        ))?;
        let reply = ep.recv()?;
        let (op, _sender, _) = decode_frame(&reply)?;
        if op != OP_ACK {
            anyhow::bail!("unexpected all-to-all submit reply op {}", op);
        }
        Ok(())
    }

    /// Fetch the assembled all-to-all matrix from the coordinator.
    fn fetch_a2a_matrix(coord: &str, rank: usize) -> Result<Vec<Vec<f32>>> {
        let mut ep = connect_with_timeout(coord)?;
        ep.send(&encode_a2a_frame(OP_A2A_RESULT, rank as u32, 0, &[]))?;
        decode_a2a_result(&ep.recv()?)
    }

    /// True all-to-all collective exchange.
    ///
    /// # Semantics
    ///
    /// `chunks[i]` is the payload this rank wants to send to rank `i`, so a
    /// participant supplies exactly one chunk per destination rank. Every rank
    /// submits all of its chunks to the coordinator (`peers[0]`), which waits
    /// until all `n * n` `(source, destination)` chunks have arrived and then
    /// assembles the result matrix:
    ///
    /// ```text
    /// result[d] = chunks[0][d] ++ chunks[1][d] ++ ... ++ chunks[n-1][d]
    /// ```
    ///
    /// Entry `d` of the returned vector is therefore the concatenation, in
    /// source-rank order, of every chunk addressed to destination `d`. Every
    /// rank receives the same matrix. For `n == 1` this is the identity
    /// (`chunks.to_vec()`) and no network I/O is performed. Supplying a number
    /// of chunks other than `peers.len()` is an error.
    pub fn all_to_all(peers: &[String], rank: usize, chunks: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let coord = coordinator(peers, rank)?;
        let n = peers.len();
        if n == 1 {
            return Ok(chunks.to_vec());
        }
        if chunks.len() != n {
            anyhow::bail!(
                "all_to_all: rank {} supplied {} chunks, expected {} (one per peer)",
                rank,
                chunks.len(),
                n
            );
        }
        for (dest, chunk) in chunks.iter().enumerate() {
            submit_a2a_chunk(coord, rank, dest, chunk)?;
        }
        fetch_a2a_matrix(coord, rank)
    }

    /// Variable-length all-to-all (all-to-allv).
    ///
    /// `chunks[i]` is the payload for destination `i`; the per-destination
    /// count is simply `chunks[i].len()`, so this delegates directly to
    /// [`all_to_all`].
    pub fn all_to_allv(
        peers: &[String],
        rank: usize,
        chunks: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        all_to_all(peers, rank, chunks)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::serve_tcp;
        use std::thread::JoinHandle;

        /// Start `n` fresh collective servers on ephemeral loopback ports and
        /// return their addresses. The accept-loop handles are kept alive for
        /// the duration of the test (they run until process exit).
        fn cluster(n: usize) -> (Vec<String>, Vec<JoinHandle<()>>) {
            let mut peers = Vec::with_capacity(n);
            let mut servers = Vec::with_capacity(n);
            for _ in 0..n {
                let state = Arc::new(CollState::new(n));
                let handler = CollState::handler(state);
                let (port, accept) = serve_tcp("127.0.0.1:0", handler).unwrap();
                peers.push(format!("127.0.0.1:{}", port));
                servers.push(accept);
            }
            (peers, servers)
        }

        /// Run one collective call per rank concurrently and collect results.
        fn run_all<T, F>(n: usize, f: F) -> Vec<T>
        where
            T: Send + 'static,
            F: Fn(Vec<String>, usize) -> T + Send + Sync + 'static,
        {
            let (peers, _servers) = cluster(n);
            let f = Arc::new(f);
            let mut threads = Vec::with_capacity(n);
            for rank in 0..n {
                let (peers, f) = (peers.clone(), Arc::clone(&f));
                threads.push(std::thread::spawn(move || f(peers, rank)));
            }
            threads
                .into_iter()
                .map(|t| t.join().expect("rank panicked"))
                .collect()
        }

        #[test]
        fn test_all_reduce_three_ranks() {
            let locals: Vec<Vec<f32>> = vec![
                vec![1.0, 2.0, 3.0],
                vec![10.0, 20.0, 30.0],
                vec![100.0, 200.0, 300.0],
            ];
            let results: Vec<Vec<f32>> = run_all(3, move |peers, rank| {
                all_reduce(&peers, rank, &locals[rank]).unwrap()
            });
            let expected = vec![111.0, 222.0, 333.0];
            for got in results {
                assert_eq!(got, expected);
            }
        }

        #[test]
        fn test_all_gather_three_ranks() {
            let locals: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0, 5.0], vec![6.0]];
            let results: Vec<Vec<f32>> = run_all(3, move |peers, rank| {
                all_gather(&peers, rank, &locals[rank]).unwrap()
            });
            let expected = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
            for got in results {
                assert_eq!(got, expected);
            }
        }

        #[test]
        fn test_broadcast_three_ranks() {
            let payload = vec![7.0, 8.0, 9.0];
            let expected = payload.clone();
            let results: Vec<Vec<f32>> = run_all(3, move |peers, rank| {
                // Root is rank 1; other ranks pass irrelevant local data.
                let local = if rank == 1 {
                    payload.clone()
                } else {
                    vec![-1.0]
                };
                broadcast(&peers, rank, 1, &local).unwrap()
            });
            for got in results {
                assert_eq!(got, expected);
            }
        }

        #[test]
        fn test_reduce_scatter_three_ranks() {
            let locals: Vec<Vec<f32>> = vec![
                vec![1.0, 2.0, 3.0],
                vec![10.0, 20.0, 30.0],
                vec![100.0, 200.0, 300.0],
            ];
            let results: Vec<Vec<f32>> = run_all(3, move |peers, rank| {
                reduce_scatter(&peers, rank, &locals[rank]).unwrap()
            });
            // Sum is [111, 222, 333], split into three single-element chunks.
            assert_eq!(results[0], vec![111.0]);
            assert_eq!(results[1], vec![222.0]);
            assert_eq!(results[2], vec![333.0]);
        }

        #[test]
        fn test_barrier_three_ranks() {
            let oks: Vec<bool> = run_all(3, |peers, rank| barrier(&peers, rank).is_ok());
            assert_eq!(oks, vec![true, true, true]);
        }

        #[test]
        fn test_all_to_all_three_ranks() {
            // chunks[src][dest] — the chunk `src` sends to `dest`.
            let chunks: Vec<Vec<Vec<f32>>> = vec![
                vec![vec![0.0], vec![1.0, 2.0], vec![3.0]],
                vec![vec![10.0], vec![11.0], vec![12.0, 13.0]],
                vec![vec![20.0, 21.0], vec![22.0], vec![23.0]],
            ];
            // result[d] = concatenation of every source's chunk for d.
            let expected: Vec<Vec<f32>> = vec![
                vec![0.0, 10.0, 20.0, 21.0],
                vec![1.0, 2.0, 11.0, 22.0],
                vec![3.0, 12.0, 13.0, 23.0],
            ];
            let results: Vec<Vec<Vec<f32>>> = run_all(3, move |peers, rank| {
                all_to_all(&peers, rank, &chunks[rank]).unwrap()
            });
            assert_eq!(results.len(), 3);
            for matrix in results {
                assert_eq!(matrix, expected);
            }
        }

        #[test]
        fn test_all_to_allv_delegates() {
            let chunks: Vec<Vec<Vec<f32>>> = vec![
                vec![vec![1.0], vec![2.0], vec![3.0]],
                vec![vec![4.0, 5.0], vec![6.0], vec![7.0]],
                vec![vec![8.0], vec![9.0], vec![10.0, 11.0]],
            ];
            let chunks_for_v = chunks.clone();
            let via_v: Vec<Vec<Vec<f32>>> = run_all(3, move |peers, rank| {
                all_to_allv(&peers, rank, &chunks_for_v[rank]).unwrap()
            });
            let via_a2a: Vec<Vec<Vec<f32>>> = run_all(3, move |peers, rank| {
                all_to_all(&peers, rank, &chunks[rank]).unwrap()
            });
            assert_eq!(via_v, via_a2a);
        }

        #[test]
        fn test_all_to_all_single_rank_identity() {
            let chunks: Vec<Vec<f32>> = vec![vec![1.5, -2.5, 3.0]];
            let expected = chunks.clone();
            let results: Vec<Vec<Vec<f32>>> = run_all(1, move |peers, rank| {
                all_to_all(&peers, rank, &chunks).unwrap()
            });
            assert_eq!(results[0], expected);
        }

        #[test]
        fn test_all_to_all_rejects_wrong_chunk_count() {
            let peers = vec![
                "127.0.0.1:1".to_string(),
                "127.0.0.1:2".to_string(),
                "127.0.0.1:3".to_string(),
            ];
            // Two chunks for three peers is malformed.
            let chunks = vec![vec![1.0], vec![2.0]];
            assert!(all_to_all(&peers, 0, &chunks).is_err());
        }

        #[test]
        fn test_single_rank_is_identity() {
            let local = vec![1.5, -2.5, 3.0];
            let expected = local.clone();
            let reduced: Vec<Vec<f32>> = run_all(1, move |peers, rank| {
                all_reduce(&peers, rank, &local).unwrap()
            });
            assert_eq!(reduced[0], expected);

            let local2 = expected.clone();
            let gathered: Vec<Vec<f32>> = run_all(1, move |peers, rank| {
                all_gather(&peers, rank, &local2).unwrap()
            });
            assert_eq!(gathered[0], expected);

            let local3 = expected.clone();
            let scattered: Vec<Vec<f32>> = run_all(1, move |peers, rank| {
                reduce_scatter(&peers, rank, &local3).unwrap()
            });
            assert_eq!(scattered[0], expected);
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------//

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    fn loopback_addr(port: u16) -> String {
        format!("127.0.0.1:{}", port)
    }

    #[test]
    fn test_rdma_transport_creates() {
        let transport = rdma_transport();
        // Should create some transport (verbs or TCP)
        assert!(matches!(
            transport,
            Ok(RdmaTransport::Verbs(_)) | Ok(RdmaTransport::Tcp { .. })
        ));
    }

    #[test]
    fn test_ibv_mr_struct() {
        let _mr: ibv_mr = ibv_mr {
            addr: null_mut(),
            length: 0,
            lkey: 0,
            rkey: 0,
        };
        // Compile-only test; no runtime check needed.
    }

    #[test]
    fn test_ibv_wc_success() {
        let wc = IbvWc {
            status: 0,
            opcode: 0,
            byte_count: 0,
            flags: 0,
        };
        assert!(wc.success());
    }

    /// Serve on an ephemeral port, echo requests back, and verify a large
    /// (>64 KiB) payload survives the framing roundtrip exactly.
    #[test]
    fn test_tcp_framed_roundtrip_large_payload() {
        let (port, _accept_thread) = serve_tcp("127.0.0.1:0", |data| Ok(data)).unwrap();
        let addr = loopback_addr(port);

        let mut client = TcpEndpoint::connect(&addr).unwrap();
        let payload: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();

        client.send(&payload).unwrap();
        let got = client.recv().unwrap();

        assert_eq!(got.len(), payload.len());
        assert_eq!(got, payload);
        assert!(payload.len() > 64 * 1024);
    }

    /// Environment-based discovery: dedupe, trim and sort.
    #[test]
    fn test_discover_endpoints_from_env() {
        let old_peers = std::env::var("NVE_PEERS").ok();
        let old_endpoint = std::env::var("NVE_RDMA_ENDPOINT").ok();

        std::env::set_var("NVE_PEERS", "host-b:2, host-a:1 ,host-b:2,,host-c:3");
        std::env::set_var("NVE_RDMA_ENDPOINT", "endpoint:9");

        let endpoints = discover_endpoints();
        assert_eq!(
            endpoints,
            vec![
                "endpoint:9".to_string(),
                "host-a:1".to_string(),
                "host-b:2".to_string(),
                "host-c:3".to_string(),
            ]
        );

        // Restore prior environment so parallel tests are not affected.
        match old_peers {
            Some(v) => std::env::set_var("NVE_PEERS", v),
            None => std::env::remove_var("NVE_PEERS"),
        }
        match old_endpoint {
            Some(v) => std::env::set_var("NVE_RDMA_ENDPOINT", v),
            None => std::env::remove_var("NVE_RDMA_ENDPOINT"),
        }
    }

    /// `send_kv_block` writes a parseable framed block.
    #[test]
    fn test_send_kv_block() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let addr = loopback_addr(port);

        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ep = TcpEndpoint::from_stream(stream);
            let frame = ep.recv().unwrap();
            let (req_id, layer, data) = parse_kv_block(&frame).unwrap();
            assert_eq!((req_id, layer), (42, 3));
            assert_eq!(data, b"hello".to_vec());
            // best-effort ack; client may already have closed
            let _ = ep.send(&[]);
        });

        send_kv_block(&addr, 42, 3, b"hello").unwrap();
        server.join().unwrap();
    }

    /// `recv_kv_block` parses a framed block sent by a peer.
    #[test]
    fn test_recv_kv_block() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let addr = loopback_addr(port);

        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut ep = TcpEndpoint::from_stream(stream);
            let frame = kv_block_frame(7, 2, b"abc");
            ep.send(&frame).unwrap();
        });

        let (req_id, layer, data) = recv_kv_block(&addr).unwrap();
        assert_eq!((req_id, layer, data), (7, 2, b"abc".to_vec()));
        server.join().unwrap();
    }

    /// `transfer_blocks` over loopback sends every block and reports the total
    /// payload byte count; the Verbs variant takes the same TCP fallback path.
    #[test]
    fn test_transfer_blocks_over_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let addr = loopback_addr(port);

        let received = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let sink = Arc::clone(&received);
        // A fire-and-forget sink: accept each connection and drain all of its
        // frames without replying (so the client never closes with unread data).
        let _server = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut ep = TcpEndpoint::from_stream(stream.unwrap());
                while let Ok(frame) = ep.recv() {
                    let (_, _, data) = parse_kv_block(&frame).unwrap();
                    sink.lock().unwrap().push(data);
                }
            }
        });

        let blocks: Vec<(u64, usize, Vec<u8>)> = vec![
            (1, 0, vec![1, 2, 3]),
            (2, 1, vec![0xAB; 100_000]),
            (3, 2, vec![0xCD; 70_000]),
        ];
        let expected: usize = blocks.iter().map(|(_, _, d)| d.len()).sum();

        // TCP transport.
        let tcp = RdmaTransport::Tcp {
            endpoint: addr.clone(),
        };
        assert_eq!(
            tcp.transfer_blocks("src", &addr, &blocks).unwrap(),
            expected
        );

        // Verbs transport falls back to TCP (stub backend).
        let verbs = RdmaTransport::Verbs(VerbsDevice::open_first().unwrap());
        assert_eq!(
            verbs.transfer_blocks("src", &addr, &blocks).unwrap(),
            expected
        );

        // Handler threads run asynchronously; poll until all blocks arrive.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if received.lock().unwrap().len() == blocks.len() * 2 {
                break;
            }
            assert!(Instant::now() < deadline, "timed out waiting for blocks");
            std::thread::sleep(Duration::from_millis(10));
        }

        let stored = received.lock().unwrap();
        assert_eq!(stored.len(), blocks.len() * 2);
        for (_, _, data) in &blocks {
            assert!(stored.iter().any(|d| d == data));
        }
    }
}
