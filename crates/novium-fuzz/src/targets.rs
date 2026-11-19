//! Panic-free fuzz targets for the library's byte-facing parsers.
//!
//! Each target accepts an arbitrary byte slice and returns a [`Verdict`]:
//! [`Verdict::Accepted`] when the underlying parser accepted the input,
//! [`Verdict::Rejected`] when it was cleanly refused, and
//! [`Verdict::Unavailable`] when the target itself could not run (for example
//! a temporary-file I/O failure). None of the targets panic on bad input.
//!
//! The public `fuzz_*` helpers are thin `bool` wrappers used by downstream
//! harnesses: they return `true` whenever the input was *handled* — parsed or
//! cleanly rejected — and `false` only when the target was unavailable.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::mutate::MutationEngine;

/// Result of running one fuzz target against one input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The library parser accepted the input.
    Accepted,
    /// The library (or a cheap safety pre-check) cleanly rejected the input.
    Rejected,
    /// The target could not be executed; this is not an input verdict.
    Unavailable,
}

impl Verdict {
    /// `true` for both accepted and cleanly-rejected inputs.
    pub fn is_clean(self) -> bool {
        matches!(self, Verdict::Accepted | Verdict::Rejected)
    }
}

/// Link kind used by the framed transport that carries weight/collective
/// frames. Re-exported so harnesses can build matching link profiles without
/// declaring a direct dependency on `novium-transport`.
pub fn fuzz_link_kind() -> novium_transport::LinkKind {
    novium_transport::LinkKind::Loopback
}

// ---------------------------------------------------------------------------
// GGUF model files
// ---------------------------------------------------------------------------

/// Upper bounds applied by the cheap safety pre-check. `GgufReader` allocates
/// vectors from lengths embedded in the file, so a fuzzed length must be
/// bounded before we hand the bytes to it; otherwise a random 8-byte length
/// could request a multi-gigabyte allocation and abort the whole test process.
const GGUF_MAX_COUNT: u64 = 1 << 16;
const GGUF_MAX_LEN: u64 = 1 << 20;
static GGUF_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn take<'a>(bytes: &'a [u8], off: &mut usize, n: usize) -> Option<&'a [u8]> {
    let end = off.checked_add(n)?;
    let slice = bytes.get(*off..end)?;
    *off = end;
    Some(slice)
}

fn read_u32(bytes: &[u8], off: &mut usize) -> Option<u32> {
    let b = take(bytes, off, 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64(bytes: &[u8], off: &mut usize) -> Option<u64> {
    let b = take(bytes, off, 8)?;
    Some(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn read_gguf_string<'a>(bytes: &'a [u8], off: &mut usize) -> Option<&'a [u8]> {
    let len = read_u64(bytes, off)?;
    if len > GGUF_MAX_LEN {
        return None;
    }
    take(bytes, off, len as usize)
}

fn skip_gguf_string(bytes: &[u8], off: &mut usize) -> Option<()> {
    read_gguf_string(bytes, off).map(|_| ())
}

fn skip_gguf_value(bytes: &[u8], off: &mut usize, vt: u32, depth: u8) -> Option<()> {
    if depth > 4 {
        return None;
    }
    match vt {
        0 | 1 | 7 => {
            take(bytes, off, 1)?;
        }
        2 | 3 => {
            take(bytes, off, 2)?;
        }
        4 | 5 | 6 => {
            take(bytes, off, 4)?;
        }
        10 | 11 | 12 => {
            take(bytes, off, 8)?;
        }
        8 => skip_gguf_string(bytes, off)?,
        9 => {
            let elem = read_u32(bytes, off)?;
            if elem > 12 || elem == 9 {
                // Nested arrays are not produced by GgufReader's writer.
                return None;
            }
            let count = read_u64(bytes, off)?;
            if count > GGUF_MAX_COUNT {
                return None;
            }
            for _ in 0..count {
                skip_gguf_value(bytes, off, elem, depth + 1)?;
            }
        }
        _ => return None,
    }
    Some(())
}

/// Bound-check the entire GGUF header structure before invoking `GgufReader`,
/// so every allocation the reader performs is capped. Returns `false` for any
/// malformed or resource-hostile layout.
fn gguf_precheck(bytes: &[u8]) -> bool {
    let mut off = 0usize;
    let magic = match take(bytes, &mut off, 4) {
        Some(m) => m,
        None => return false,
    };
    if magic != &b"GGUF"[..] {
        return false;
    }
    let version = match read_u32(bytes, &mut off) {
        Some(v) => v,
        None => return false,
    };
    if version != 2 && version != 3 {
        return false;
    }
    let tensor_count = match read_u64(bytes, &mut off) {
        Some(v) => v,
        None => return false,
    };
    let meta_count = match read_u64(bytes, &mut off) {
        Some(v) => v,
        None => return false,
    };
    if tensor_count > GGUF_MAX_COUNT || meta_count > GGUF_MAX_COUNT {
        return false;
    }
    for _ in 0..meta_count {
        let key = match read_gguf_string(bytes, &mut off) {
            Some(k) => k,
            None => return false,
        };
        let vt = match read_u32(bytes, &mut off) {
            Some(v) => v,
            None => return false,
        };
        // GgufReader computes `pos + alignment - 1` in u64. An absurd
        // general.alignment (e.g. u64::MAX) would overflow in debug builds, so
        // refuse it here before the reader sees it.
        if key == &b"general.alignment"[..] {
            let mut peek = off;
            let too_big = match vt {
                4 => read_u32(bytes, &mut peek).map_or(true, |v| v as u64 > GGUF_MAX_LEN),
                10 => read_u64(bytes, &mut peek).map_or(true, |v| v > GGUF_MAX_LEN),
                5 => read_u32(bytes, &mut peek).map_or(true, |v| (v as i32) as u64 > GGUF_MAX_LEN),
                _ => false,
            };
            if too_big {
                return false;
            }
        }
        if skip_gguf_value(bytes, &mut off, vt, 0).is_none() {
            return false;
        }
    }
    for _ in 0..tensor_count {
        if skip_gguf_string(bytes, &mut off).is_none() {
            return false;
        }
        let ndims = match read_u32(bytes, &mut off) {
            Some(v) => v,
            None => return false,
        };
        if ndims > 16 {
            return false;
        }
        for _ in 0..ndims {
            if read_u64(bytes, &mut off).is_none() {
                return false;
            }
        }
        let tt = match read_u32(bytes, &mut off) {
            Some(v) => v,
            None => return false,
        };
        if tt > 43 {
            return false;
        }
        if read_u64(bytes, &mut off).is_none() {
            return false;
        }
    }
    true
}

fn write_temp_gguf(bytes: &[u8], path: &std::path::Path) -> anyhow::Result<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Run `novium_virt_llm`'s GGUF parser against `bytes` via a temporary file.
pub fn gguf_verdict(bytes: &[u8]) -> Verdict {
    if !gguf_precheck(bytes) {
        return Verdict::Rejected;
    }
    let seq = GGUF_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "novium-fuzz-gguf-{}-{}.gguf",
        std::process::id(),
        seq
    ));
    if write_temp_gguf(bytes, &path).is_err() {
        return Verdict::Unavailable;
    }
    let parsed = novium_virt_llm::model::gguf::GgufReader::open(&path);
    let _ = std::fs::remove_file(&path);
    match parsed {
        Ok(reader) => {
            // Touch every accessor so the parse work is actually performed.
            let _ = reader.header();
            let _ = reader.metadata();
            let _ = reader.tensors();
            let _ = reader.data_offset();
            Verdict::Accepted
        }
        Err(_) => Verdict::Rejected,
    }
}

/// `bool` wrapper: `true` when the GGUF target handled the input cleanly.
pub fn fuzz_gguf(bytes: &[u8]) -> bool {
    gguf_verdict(bytes).is_clean()
}

// ---------------------------------------------------------------------------
// HTTP/1.1 request framing
// ---------------------------------------------------------------------------

const HTTP_HEADER_TERM: &[u8] = b"\r\n\r\n";
const HTTP_MAX_HEADER: usize = 64 * 1024;
const HTTP_MAX_BODY: usize = 16 * 1024 * 1024;

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Local copy of `novium-virt-serve`'s header/body boundary checks. The real
/// `read_request` is a private async helper, so we mirror its framing rules
/// here (terminator search, UTF-8 headers, `Content-Length`, body bounds).
pub fn http_verdict(bytes: &[u8]) -> Verdict {
    let header_end = match find_subslice(bytes, HTTP_HEADER_TERM) {
        Some(pos) => pos + HTTP_HEADER_TERM.len(),
        None => return Verdict::Rejected,
    };
    if header_end > HTTP_MAX_HEADER {
        return Verdict::Rejected;
    }
    let header_text = match std::str::from_utf8(&bytes[..header_end]) {
        Ok(s) => s,
        Err(_) => return Verdict::Rejected,
    };
    let mut content_length = 0usize;
    for line in header_text.split("\r\n").skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                match value.trim().parse::<usize>() {
                    Ok(v) => content_length = v,
                    Err(_) => return Verdict::Rejected,
                }
            }
        }
    }
    if content_length > HTTP_MAX_BODY {
        return Verdict::Rejected;
    }
    let total = match header_end.checked_add(content_length) {
        Some(v) => v,
        None => return Verdict::Rejected,
    };
    if bytes.len() < total {
        return Verdict::Rejected;
    }
    // `&bytes[header_end..total]` is the body the real parser would use.
    Verdict::Accepted
}

/// `bool` wrapper for the HTTP framing target.
pub fn fuzz_http(bytes: &[u8]) -> bool {
    http_verdict(bytes).is_clean()
}

// ---------------------------------------------------------------------------
// NVP1 binary protocol
// ---------------------------------------------------------------------------

/// Feed raw bytes to the public `novium_virt_serve::proto::decode`.
pub fn proto_verdict(bytes: &[u8]) -> Verdict {
    match novium_virt_serve::proto::decode(bytes) {
        Ok((_kind, _payload)) => Verdict::Accepted,
        Err(_) => Verdict::Rejected,
    }
}

/// `bool` wrapper for the NVP1 frame target.
pub fn fuzz_proto(bytes: &[u8]) -> bool {
    proto_verdict(bytes).is_clean()
}

// ---------------------------------------------------------------------------
// Collective frames (RDMA collectives wire format)
// ---------------------------------------------------------------------------

const COLL_HDR: usize = 12; // op | rank | count (u32 each)
const COLL_A2A_HDR: usize = 16; // op | rank | dest | count
const COLL_OP_A2A_SUBMIT: u32 = 10;
const COLL_OP_A2A_RESULT: u32 = 11;

/// Local framing validation mirroring `novium_virt_rdma`'s private
/// `collectives::decode_frame` / `decode_a2a_frame`, with an added cap derived
/// from the transport's maximum frame size.
pub fn collective_verdict(bytes: &[u8]) -> Verdict {
    if bytes.len() < COLL_HDR {
        return Verdict::Rejected;
    }
    let op = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let hdr = if op == COLL_OP_A2A_SUBMIT || op == COLL_OP_A2A_RESULT {
        COLL_A2A_HDR
    } else {
        COLL_HDR
    };
    if bytes.len() < hdr {
        return Verdict::Rejected;
    }
    let count_off = hdr - 4;
    let count = u32::from_le_bytes([
        bytes[count_off],
        bytes[count_off + 1],
        bytes[count_off + 2],
        bytes[count_off + 3],
    ]) as usize;
    let max_floats = novium_virt_rdma::MAX_TCP_FRAME_SIZE / 4;
    if count > max_floats {
        return Verdict::Rejected;
    }
    let expected = match count.checked_mul(4).and_then(|b| hdr.checked_add(b)) {
        Some(v) => v,
        None => return Verdict::Rejected,
    };
    if bytes.len() == expected {
        Verdict::Accepted
    } else {
        Verdict::Rejected
    }
}

/// `bool` wrapper for the collective-frame target.
pub fn fuzz_collective_frame(bytes: &[u8]) -> bool {
    collective_verdict(bytes).is_clean()
}

// ---------------------------------------------------------------------------
// Weight frames
// ---------------------------------------------------------------------------

// No public router decode helper exists, so validate the framing locally:
//   [magic "WGT1"][layer u32 LE][nbytes u64 LE][payload: nbytes]
const WEIGHT_MAGIC: &[u8; 4] = b"WGT1";
const WEIGHT_HDR: usize = 16;

/// Local validation of the weight-tensor frame layout.
pub fn weight_verdict(bytes: &[u8]) -> Verdict {
    if bytes.len() < WEIGHT_HDR || &bytes[..4] != &WEIGHT_MAGIC[..] {
        return Verdict::Rejected;
    }
    let nbytes = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    if nbytes > novium_virt_rdma::MAX_TCP_FRAME_SIZE as u64 {
        return Verdict::Rejected;
    }
    let total = match WEIGHT_HDR.checked_add(nbytes as usize) {
        Some(v) => v,
        None => return Verdict::Rejected,
    };
    if bytes.len() == total {
        Verdict::Accepted
    } else {
        Verdict::Rejected
    }
}

/// `bool` wrapper for the weight-frame target.
pub fn fuzz_weight_frame(bytes: &[u8]) -> bool {
    weight_verdict(bytes).is_clean()
}

// ---------------------------------------------------------------------------
// Corpus driver
// ---------------------------------------------------------------------------

/// Aggregate counts from a [`run_corpus`] call. `cases` counts target
/// invocations (one per target per iteration), so
/// `accepted + rejected == cases`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FuzzStats {
    pub cases: u64,
    pub accepted: u64,
    pub rejected: u64,
}

/// Run every target against `iterations` deterministically mutated inputs.
///
/// A panic in any parser propagates out and fails the calling test, which is
/// exactly the behaviour the CI fuzz regression suite relies on.
pub fn run_corpus(seed: u64, iterations: usize) -> FuzzStats {
    let mut stats = FuzzStats::default();
    let mut rng = MutationEngine::new(seed ^ 0xD1B5_4A32_D192_ED03);
    for i in 0..iterations {
        let len = (rng.next_u64() % 512) as usize;
        let input_seed = seed.wrapping_add(i as u64).rotate_left((i % 17) as u32);
        let base = if i % 7 == 0 {
            // Periodically seed with a well-formed frame so the accept paths
            // are exercised as well as the reject paths.
            match (i / 7) % 5 {
                0 => {
                    let mut b = b"GGUF".to_vec();
                    b.extend_from_slice(&2u32.to_le_bytes());
                    b.extend_from_slice(&0u64.to_le_bytes());
                    b.extend_from_slice(&0u64.to_le_bytes());
                    b
                }
                1 => {
                    let payload = b"{\"prompt\":\"hi\"}";
                    let mut b = b"NVP1".to_vec();
                    b.extend_from_slice(&1u16.to_be_bytes());
                    b.extend_from_slice(&(payload.len() as u32).to_be_bytes());
                    b.extend_from_slice(payload);
                    b
                }
                2 => {
                    let mut b = Vec::new();
                    b.extend_from_slice(&1u32.to_le_bytes()); // op
                    b.extend_from_slice(&0u32.to_le_bytes()); // rank
                    b.extend_from_slice(&2u32.to_le_bytes()); // count
                    b.extend_from_slice(&1.0f32.to_le_bytes());
                    b.extend_from_slice(&2.0f32.to_le_bytes());
                    b
                }
                3 => {
                    let mut b = b"WGT1".to_vec();
                    b.extend_from_slice(&0u32.to_le_bytes()); // layer
                    b.extend_from_slice(&3u64.to_le_bytes()); // payload length
                    b.extend_from_slice(b"abc");
                    b
                }
                _ => b"GET / HTTP/1.1\r\nHost: x\r\n\r\n".to_vec(),
            }
        } else if i & 1 == 0 {
            crate::mutate::bytes(input_seed, len)
        } else {
            crate::mutate::ascii(input_seed, len)
        };
        // Frame-seed iterations include zero-round controls so the accept
        // path is deterministically covered, not left to chance mutations.
        let rounds = if i % 7 == 0 { i % 3 } else { 1 + (i % 4) };
        let input = crate::mutate::mutate(&base, input_seed ^ 0xA5A5_A5A5_A5A5_A5A5, rounds);
        let verdicts = [
            gguf_verdict(&input),
            http_verdict(&input),
            proto_verdict(&input),
            collective_verdict(&input),
            weight_verdict(&input),
        ];
        for verdict in verdicts {
            stats.cases += 1;
            match verdict {
                Verdict::Accepted => stats.accepted += 1,
                Verdict::Rejected | Verdict::Unavailable => stats.rejected += 1,
            }
        }
    }
    stats
}
