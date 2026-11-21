//! Deterministic replay manifests for Novium Virtualization engine runs.
//!
//! A [`ReplayRecorder`] captures every agent request, placement decision,
//! KV-cache mutation, migration and sampled token as an ordered
//! [`ReplayEvent`]. Calling [`ReplayRecorder::finish`] seals the stream into a
//! [`ReplayManifest`] carrying a stable content hash. A [`ReplayVerifier`] can
//! then compare a freshly produced run against a recorded manifest and report
//! the exact event index of the first divergence.
//!
//! # Determinism
//!
//! Nothing in this module reads wall-clock time, process-global state or a
//! randomly seeded hasher. Timestamps are *logical*: [`ReplayRecorder`]
//! advances its clock by one millisecond per recorded event. Content hashing
//! uses a fixed FNV-1a over little-endian bytes (see [`StableHasher`]), so
//! the same event stream yields the same [`ReplayManifest::final_hash`] across
//! processes, platforms and Rust versions — a prerequisite for bit-for-bit
//! regression replay.
//!
//! # Serialization
//!
//! Serialization goes through `serde_json`: [`ReplayManifest::to_json`] and
//! [`ReplayManifest::from_json`]. The JSON is canonical for derived structs
//! because field order is fixed; `serde_json` maps are key-sorted by default.
//! Add `serde_json = { workspace = true }` to this crate's `Cargo.toml`.
//!
//! # Note on `Copy`
//!
//! The requested derive list includes `Copy`, but `ReplayKind` owns `String`
//! fields and `String` is not `Copy`, so deriving `Copy` is impossible without
//! changing the specified field types. All other derives are kept and
//! [`ReplayRecorder::record`] takes the kind by value, so no `Copy` bound is
//! required by the API.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Bumped whenever the manifest layout or hashing scheme changes incompatibly.
pub const REPLAY_FORMAT_VERSION: u32 = 1;

/// A single recorded occurrence in a replay stream.
///
/// `Copy` is intentionally omitted: the `String`-bearing variants cannot be
/// `Copy`. Every other requested derive is present.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReplayKind {
    /// An incoming agent request, identified by content hashes.
    Request { prompt_hash: u64, params_hash: u64 },
    /// Where a phase was placed and what latency the model expected.
    Placement {
        phase: String,
        device: String,
        expect_ms_micros: u64,
    },
    /// A sampled output token and its log-probability (fixed point, micro units).
    Token { id: u32, logprob_micros: i64 },
    /// KV state moved between devices.
    Migration {
        from: String,
        to: String,
        bytes: u64,
    },
    /// A zero-copy KV context share was established.
    ContextShare { id: u64 },
    /// One request/layer's KV contents were mutated; `hash` is the content hash.
    KvMutation { req: u64, layer: usize, hash: u64 },
}

impl ReplayKind {
    /// Feed a stable, unambiguous encoding of this kind into `h`.
    /// Each variant carries a distinct tag byte so different variants with
    /// coincidentally equal numeric fields cannot collide.
    fn hash_into(&self, h: &mut StableHasher) {
        match self {
            ReplayKind::Request {
                prompt_hash,
                params_hash,
            } => {
                h.write_u8(0);
                h.write_u64(*prompt_hash);
                h.write_u64(*params_hash);
            }
            ReplayKind::Placement {
                phase,
                device,
                expect_ms_micros,
            } => {
                h.write_u8(1);
                h.write_str(phase);
                h.write_str(device);
                h.write_u64(*expect_ms_micros);
            }
            ReplayKind::Token { id, logprob_micros } => {
                h.write_u8(2);
                h.write_u32(*id);
                h.write_i64(*logprob_micros);
            }
            ReplayKind::Migration { from, to, bytes } => {
                h.write_u8(3);
                h.write_str(from);
                h.write_str(to);
                h.write_u64(*bytes);
            }
            ReplayKind::ContextShare { id } => {
                h.write_u8(4);
                h.write_u64(*id);
            }
            ReplayKind::KvMutation { req, layer, hash } => {
                h.write_u8(5);
                h.write_u64(*req);
                h.write_usize(*layer);
                h.write_u64(*hash);
            }
        }
    }
}

/// One event in a replay stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayEvent {
    /// Monotonic, zero-based position in the stream.
    pub seq: u64,
    /// Logical timestamp in milliseconds (one tick per recorded event).
    pub t_ms: u64,
    /// What happened at this step.
    pub kind: ReplayKind,
}

/// The sealed, serializable result of a recorded run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayManifest {
    /// Format version; see [`REPLAY_FORMAT_VERSION`].
    pub version: u32,
    /// Caller-supplied identifier tying the manifest to a run.
    pub run_id: String,
    /// RNG/decision seed the run started from.
    pub seed: u64,
    /// Ordered event stream.
    pub events: Vec<ReplayEvent>,
    /// Stable hash of `events` (see [`events_hash`]); used for fast integrity checks.
    pub final_hash: u64,
}

impl ReplayManifest {
    /// Serialize this manifest to canonical JSON.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Deserialize a manifest previously produced by [`ReplayManifest::to_json`].
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }
}

/// Collects events during a run and seals them into a [`ReplayManifest`].
pub struct ReplayRecorder {
    run_id: String,
    seed: u64,
    events: Vec<ReplayEvent>,
    clock: u64,
}

impl ReplayRecorder {
    /// Start a new recording. `run_id` may be a `String` or `&str`.
    pub fn new(run_id: impl Into<String>, seed: u64) -> Self {
        Self {
            run_id: run_id.into(),
            seed,
            events: Vec::new(),
            clock: 0,
        }
    }

    /// Append one event. `seq` is the current event count and `t_ms` is the
    /// current logical clock; the clock then advances by one millisecond.
    pub fn record(&mut self, kind: ReplayKind) {
        let seq = self.events.len() as u64;
        let t_ms = self.clock;
        self.clock = self.clock.saturating_add(1);
        self.events.push(ReplayEvent { seq, t_ms, kind });
    }

    /// Seal the recording into an immutable, hash-stamped manifest.
    pub fn finish(self) -> ReplayManifest {
        let final_hash = events_hash(&self.events);
        ReplayManifest {
            version: REPLAY_FORMAT_VERSION,
            run_id: self.run_id,
            seed: self.seed,
            events: self.events,
            final_hash,
        }
    }
}

/// Outcome of a [`ReplayVerifier::verify`] call.
#[derive(Debug)]
pub struct ReplayReport {
    /// `true` only when every compared field matched.
    pub ok: bool,
    /// Zero-based event index of the first mismatch, if the events diverged.
    pub first_divergence: Option<usize>,
    /// Human-readable explanation when `ok` is `false`.
    pub reason: Option<String>,
    /// Number of events successfully compared before divergence (or total on success).
    pub events_checked: usize,
}

/// Compares a produced manifest against a recorded, expected one.
pub struct ReplayVerifier {
    expected: ReplayManifest,
}

impl ReplayVerifier {
    pub fn new(expected: ReplayManifest) -> Self {
        Self { expected }
    }

    /// Compare `actual` against the stored expectation.
    ///
    /// Fields are checked in order: version, run_id, seed, events (in sequence),
    /// then `final_hash`. A mismatch in the event stream sets
    /// [`ReplayReport::first_divergence`] to the offending index. Non-event
    /// mismatches leave it as `None` and set only the reason.
    pub fn verify(&self, actual: &ReplayManifest) -> Result<ReplayReport> {
        let exp = &self.expected;
        let mut report = ReplayReport {
            ok: false,
            first_divergence: None,
            reason: None,
            events_checked: 0,
        };

        if actual.version != exp.version {
            report.reason = Some(format!(
                "version mismatch: expected {}, got {}",
                exp.version, actual.version
            ));
            return Ok(report);
        }
        if actual.run_id != exp.run_id {
            report.reason = Some(format!(
                "run_id mismatch: expected {:?}, got {:?}",
                exp.run_id, actual.run_id
            ));
            return Ok(report);
        }
        if actual.seed != exp.seed {
            report.reason = Some(format!(
                "seed mismatch: expected {}, got {}",
                exp.seed, actual.seed
            ));
            return Ok(report);
        }

        let common = exp.events.len().min(actual.events.len());
        for i in 0..common {
            if exp.events[i] != actual.events[i] {
                report.first_divergence = Some(i);
                report.events_checked = i;
                report.reason = Some(format!(
                    "event {i} diverged: expected {:?}, got {:?}",
                    exp.events[i], actual.events[i]
                ));
                return Ok(report);
            }
        }

        if actual.events.len() != exp.events.len() {
            report.first_divergence = Some(common);
            report.events_checked = common;
            report.reason = Some(format!(
                "event count mismatch: expected {}, got {}",
                exp.events.len(),
                actual.events.len()
            ));
            return Ok(report);
        }

        report.events_checked = exp.events.len();

        if actual.final_hash != exp.final_hash {
            report.reason = Some(format!(
                "final_hash mismatch: expected {:016x}, got {:016x}",
                exp.final_hash, actual.final_hash
            ));
            return Ok(report);
        }

        report.ok = true;
        Ok(report)
    }
}

/// Stable FNV-1a 64-bit hasher.
///
/// FNV-1a is used instead of `std::collections::hash_map::DefaultHasher`
/// because the latter's algorithm and seeding are unspecified and may change
/// between Rust releases, which would break bit-for-bit replay.
struct StableHasher {
    state: u64,
}

impl StableHasher {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self {
            state: Self::OFFSET,
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= b as u64;
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write(&[v]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write(&v.to_le_bytes());
    }

    fn write_i64(&mut self, v: i64) {
        self.write(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write(&v.to_le_bytes());
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write(s.as_bytes());
    }

    fn finish(self) -> u64 {
        self.state
    }
}

/// Hash an ordered token stream. Length is included so `[1, 2]` and `[1, 2, 0]`
/// cannot collide.
pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h = StableHasher::new();
    h.write_u64(tokens.len() as u64);
    for &t in tokens {
        h.write_u32(t);
    }
    h.finish()
}

/// Hash a serializable parameter set via canonical JSON.
///
/// The value is routed through `serde_json::Value` (whose map is key-sorted by
/// default), giving a stable byte string independent of source field order.
/// Serialization failures fall back to `null` rather than panicking so hashing
/// is infallible.
pub fn hash_params_json<T: Serialize>(p: &T) -> u64 {
    let value = serde_json::to_value(p).unwrap_or(serde_json::Value::Null);
    let canonical = serde_json::to_string(&value).unwrap_or_default();
    let mut h = StableHasher::new();
    h.write(canonical.as_bytes());
    h.finish()
}

/// Compute the stable content hash of an event stream (the value stored in
/// [`ReplayManifest::final_hash`]).
fn events_hash(events: &[ReplayEvent]) -> u64 {
    let mut h = StableHasher::new();
    h.write_u64(events.len() as u64);
    for e in events {
        h.write_u64(e.seq);
        h.write_u64(e.t_ms);
        e.kind.hash_into(&mut h);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn sample_manifest() -> ReplayManifest {
        let mut rec = ReplayRecorder::new("run-42", 0xDEAD_BEEF);
        rec.record(ReplayKind::Request {
            prompt_hash: hash_tokens(&[10, 20, 30]),
            params_hash: hash_params_json(&BTreeMap::from([("temp", 0.7), ("top_k", 50.0)])),
        });
        rec.record(ReplayKind::Placement {
            phase: "prefill".into(),
            device: "gpu-cluster".into(),
            expect_ms_micros: 12_345_678,
        });
        rec.record(ReplayKind::KvMutation {
            req: 7,
            layer: 3,
            hash: hash_tokens(&[1, 2, 3]),
        });
        rec.record(ReplayKind::Token {
            id: 42,
            logprob_micros: -1_250_000,
        });
        rec.record(ReplayKind::Migration {
            from: "gpu-cluster".into(),
            to: "edge-npu".into(),
            bytes: 4096,
        });
        rec.record(ReplayKind::ContextShare { id: 99 });
        rec.finish()
    }

    #[test]
    fn record_serialize_deserialize_verify_equality() {
        let manifest = sample_manifest();
        assert_eq!(manifest.version, REPLAY_FORMAT_VERSION);

        let json = manifest.to_json().unwrap();
        let restored = ReplayManifest::from_json(&json).unwrap();
        assert_eq!(restored.final_hash, manifest.final_hash);

        let verifier = ReplayVerifier::new(manifest.clone());
        let report = verifier.verify(&restored).unwrap();
        assert!(report.ok, "verification failed: {:?}", report.reason);
        assert_eq!(report.first_divergence, None);
        assert_eq!(report.events_checked, manifest.events.len());
    }

    #[test]
    fn verify_detects_mutated_token_at_exact_index() {
        let manifest = sample_manifest();
        // The Token event is at index 3.
        let token_index = manifest
            .events
            .iter()
            .position(|e| matches!(e.kind, ReplayKind::Token { .. }))
            .unwrap();
        assert_eq!(token_index, 3);

        let mut tampered = manifest.clone();
        if let ReplayKind::Token { id, .. } = &mut tampered.events[token_index].kind {
            *id = *id + 1;
        }

        let verifier = ReplayVerifier::new(manifest);
        let report = verifier.verify(&tampered).unwrap();
        assert!(!report.ok);
        assert_eq!(report.first_divergence, Some(token_index));
        assert_eq!(report.events_checked, token_index);
        assert!(report.reason.is_some());
    }

    #[test]
    fn verify_detects_metadata_and_length_mismatches() {
        let manifest = sample_manifest();
        let verifier = ReplayVerifier::new(manifest.clone());

        let mut wrong_seed = manifest.clone();
        wrong_seed.seed ^= 1;
        let r = verifier.verify(&wrong_seed).unwrap();
        assert!(!r.ok && r.first_divergence.is_none());

        let mut shorter = manifest.clone();
        shorter.events.pop();
        let r = verifier.verify(&shorter).unwrap();
        assert!(!r.ok);
        assert_eq!(r.first_divergence, Some(manifest.events.len() - 1));
    }

    #[test]
    fn hash_helpers_are_stable_and_discriminating() {
        let a = [1u32, 2, 3, 4];
        let b = [1u32, 2, 3, 4];
        let c = [1u32, 2, 3, 5];
        assert_eq!(hash_tokens(&a), hash_tokens(&b));
        assert_ne!(hash_tokens(&a), hash_tokens(&c));
        assert_ne!(hash_tokens(&[1, 2]), hash_tokens(&[1, 2, 0]));

        let p1 = BTreeMap::from([("b", 2), ("a", 1)]);
        let p2 = BTreeMap::from([("a", 1), ("b", 2)]);
        assert_eq!(hash_params_json(&p1), hash_params_json(&p2));

        // Manifest JSON is byte-stable across repeated serialization.
        let m = sample_manifest();
        assert_eq!(m.to_json().unwrap(), m.to_json().unwrap());
    }

    #[test]
    fn final_hash_is_pure_function_of_events() {
        let m1 = sample_manifest();
        let m2 = sample_manifest();
        assert_eq!(m1.final_hash, m2.final_hash);
        assert_eq!(m1.final_hash, events_hash(&m1.events));
    }
}
