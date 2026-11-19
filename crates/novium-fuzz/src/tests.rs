//! Deterministic regression suite for the fuzz harness.
//!
//! Every loop below runs at least 500 independently seeded inputs through a
//! target. A panic in any parser propagates and fails the test; the explicit
//! malformed/overflow cases pin down clean-rejection behaviour.

use super::{targets, Verdict};

const SEED: u64 = 0x1234_5678_9ABC_DEF0;

/// Build a varied, deterministic input for iteration `i`.
fn input_for(i: usize) -> Vec<u8> {
    let seed = SEED.wrapping_add(i as u64).rotate_left((i % 13) as u32);
    let len = 8 + (i % 256);
    let base = if i % 3 == 0 {
        crate::mutate::bytes(seed, len)
    } else if i % 3 == 1 {
        crate::mutate::ascii(seed, len)
    } else {
        // Frame-like seeds so a fraction of inputs reach deeper parse paths.
        match i % 5 {
            0 => b"GGUF".to_vec(),
            1 => b"NVP1".to_vec(),
            2 => b"WGT1".to_vec(),
            3 => b"POST / HTTP/1.1\r\nContent-Length: 4\r\n\r\nbody".to_vec(),
            _ => Vec::new(),
        }
    };
    crate::mutate::mutate(&base, seed, 1 + (i % 3))
}

fn proto_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = b"NVP1".to_vec();
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

fn collective_frame(op: u32, rank: u32, values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&op.to_le_bytes());
    out.extend_from_slice(&rank.to_le_bytes());
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn a2a_frame(op: u32, rank: u32, dest: u32, values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&op.to_le_bytes());
    out.extend_from_slice(&rank.to_le_bytes());
    out.extend_from_slice(&dest.to_le_bytes());
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn weight_frame(layer: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = b"WGT1".to_vec();
    out.extend_from_slice(&layer.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn gguf_empty() -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out
}

#[test]
fn gguf_600_cases_never_panic() {
    for i in 0..600 {
        let input = input_for(i);
        assert!(targets::fuzz_gguf(&input));
    }
}

#[test]
fn http_600_cases_never_panic() {
    for i in 0..600 {
        let input = input_for(i);
        assert!(targets::fuzz_http(&input));
    }
}

#[test]
fn proto_600_cases_never_panic() {
    for i in 0..600 {
        let input = input_for(i);
        assert!(targets::fuzz_proto(&input));
    }
}

#[test]
fn collective_600_cases_never_panic() {
    for i in 0..600 {
        let input = input_for(i);
        assert!(targets::fuzz_collective_frame(&input));
    }
}

#[test]
fn weight_600_cases_never_panic() {
    for i in 0..600 {
        let input = input_for(i);
        assert!(targets::fuzz_weight_frame(&input));
    }
}

#[test]
fn gguf_malformed_header_length_overflow() {
    // Empty and truncated inputs are cleanly rejected.
    assert_eq!(targets::gguf_verdict(b""), Verdict::Rejected);
    assert_eq!(targets::gguf_verdict(b"GGUF"), Verdict::Rejected);
    assert_eq!(
        targets::gguf_verdict(&b"GGUF\x02\x00\x00\x00"[..]),
        Verdict::Rejected
    );

    // Bad magic / bad version.
    let mut bad_magic = gguf_empty();
    bad_magic[0] = b'X';
    assert_eq!(targets::gguf_verdict(&bad_magic), Verdict::Rejected);
    let mut bad_version = gguf_empty();
    bad_version[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(targets::gguf_verdict(&bad_version), Verdict::Rejected);

    // Count overflow: u64::MAX tensor / metadata counts must never reach
    // GgufReader's allocating loop.
    let mut huge_tensors = gguf_empty();
    huge_tensors[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(targets::gguf_verdict(&huge_tensors), Verdict::Rejected);
    let mut huge_meta = gguf_empty();
    huge_meta[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(targets::gguf_verdict(&huge_meta), Verdict::Rejected);

    // A minimal, well-formed header is accepted by the real parser.
    assert_eq!(targets::gguf_verdict(&gguf_empty()), Verdict::Accepted);
    assert!(targets::fuzz_gguf(&gguf_empty()));
}

#[test]
fn http_malformed_header_length_overflow() {
    assert_eq!(targets::http_verdict(b""), Verdict::Rejected);
    assert_eq!(
        targets::http_verdict(b"GET / HTTP/1.1\r\n"),
        Verdict::Rejected
    );
    // Invalid UTF-8 in the header block.
    assert_eq!(
        targets::http_verdict(b"GET / HTTP/1.1\r\nBad: \xff\r\n\r\n"),
        Verdict::Rejected
    );
    // Non-numeric and overflowing Content-Length.
    assert_eq!(
        targets::http_verdict(b"POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n"),
        Verdict::Rejected
    );
    assert_eq!(
        targets::http_verdict(
            b"POST / HTTP/1.1\r\nContent-Length: 999999999999999999999999\r\n\r\n"
        ),
        Verdict::Rejected
    );
    // Content-Length above the body cap, and a truncated body.
    assert_eq!(
        targets::http_verdict(b"POST / HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"),
        Verdict::Rejected
    );
    assert_eq!(
        targets::http_verdict(b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort"),
        Verdict::Rejected
    );
    // Well-formed request with no body.
    assert_eq!(
        targets::http_verdict(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n"),
        Verdict::Accepted
    );
}

#[test]
fn proto_malformed_header_length_overflow() {
    assert_eq!(targets::proto_verdict(b""), Verdict::Rejected);
    assert_eq!(targets::proto_verdict(b"NVP1\x00\x01"), Verdict::Rejected);
    let mut bad_magic = proto_frame(b"abc");
    bad_magic[0] = b'X';
    assert_eq!(targets::proto_verdict(&bad_magic), Verdict::Rejected);
    let mut huge_len = proto_frame(b"abc");
    huge_len[6..10].copy_from_slice(&u32::MAX.to_be_bytes());
    assert_eq!(targets::proto_verdict(&huge_len), Verdict::Rejected);
    let mut truncated = proto_frame(b"abc");
    truncated.truncate(truncated.len() - 1);
    assert_eq!(targets::proto_verdict(&truncated), Verdict::Rejected);
    assert_eq!(
        targets::proto_verdict(&proto_frame(b"abc")),
        Verdict::Accepted
    );
}

#[test]
fn collective_malformed_header_length_overflow() {
    assert_eq!(targets::collective_verdict(b""), Verdict::Rejected);
    assert_eq!(targets::collective_verdict(&[0u8; 11]), Verdict::Rejected);
    let mut huge = collective_frame(1, 0, &[1.0]);
    huge[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(targets::collective_verdict(&huge), Verdict::Rejected);
    let mut mismatch = collective_frame(1, 0, &[1.0, 2.0]);
    mismatch.pop();
    assert_eq!(targets::collective_verdict(&mismatch), Verdict::Rejected);
    assert_eq!(
        targets::collective_verdict(&collective_frame(1, 0, &[1.0, 2.0])),
        Verdict::Accepted
    );
    // All-to-all frames carry an extra `dest` field (extra-wide header).
    assert_eq!(
        targets::collective_verdict(&a2a_frame(10, 0, 1, &[3.0])),
        Verdict::Accepted
    );
    assert_eq!(
        targets::collective_verdict(&a2a_frame(11, 0, 0, &[])),
        Verdict::Accepted
    );
}

#[test]
fn weight_malformed_header_length_overflow() {
    assert_eq!(targets::weight_verdict(b""), Verdict::Rejected);
    assert_eq!(targets::weight_verdict(&[0u8; 16]), Verdict::Rejected);
    let mut bad_magic = weight_frame(0, b"abc");
    bad_magic[0] = b'X';
    assert_eq!(targets::weight_verdict(&bad_magic), Verdict::Rejected);
    let mut huge = weight_frame(0, b"abc");
    huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(targets::weight_verdict(&huge), Verdict::Rejected);
    let mut mismatch = weight_frame(0, b"abc");
    mismatch.pop();
    assert_eq!(targets::weight_verdict(&mismatch), Verdict::Rejected);
    assert_eq!(
        targets::weight_verdict(&weight_frame(7, b"abc")),
        Verdict::Accepted
    );
}

#[test]
fn mutation_engine_is_deterministic() {
    assert_eq!(
        crate::mutate::bytes(SEED, 128),
        crate::mutate::bytes(SEED, 128)
    );
    assert_eq!(
        crate::mutate::ascii(SEED, 128),
        crate::mutate::ascii(SEED, 128)
    );
    let base = b"GGUF\x02\x00\x00\x00";
    assert_eq!(
        crate::mutate::mutate(base, SEED, 5),
        crate::mutate::mutate(base, SEED, 5)
    );
    assert!(crate::mutate::ascii(SEED, 64)
        .iter()
        .all(|&b| (0x20..=0x7e).contains(&b)));
    // Mutation never exceeds the safety cap.
    let big = crate::mutate::mutate(&[0u8; 16], SEED, 50);
    assert!(big.len() <= crate::mutate::MAX_BUFFER_LEN);
}

#[test]
fn corpus_stats_are_consistent_and_deterministic() {
    let iterations = 200;
    let a = targets::run_corpus(SEED, iterations);
    let b = targets::run_corpus(SEED, iterations);
    assert_eq!(a, b);
    assert_eq!(a.cases, (iterations as u64) * 5);
    assert_eq!(a.accepted + a.rejected, a.cases);
    // At least some of the frame-like seeds should decode successfully.
    assert!(a.accepted > 0);
}

#[test]
fn zero_seed_engine_is_not_degenerate() {
    // A zero seed must still produce a non-trivial byte stream.
    let bytes = crate::mutate::bytes(0, 64);
    assert!(bytes.iter().any(|&b| b != 0));
}
