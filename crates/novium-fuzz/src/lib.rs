//! Fuzz-style robustness testing for the Novium virtualization engine.
//!
//! The crate provides a deterministic mutation engine ([`mutate`]) and a set
//! of byte-facing fuzz targets ([`targets`]) that exercise the library's
//! parsers with arbitrary input. No external fuzzing runtime is required: a
//! plain `cargo test -p novium-fuzz` runs the full regression corpus, and
//! `scripts/check-panics.sh` guards library code against newly introduced
//! panicking calls.

pub mod mutate;
pub mod targets;

#[cfg(test)]
mod tests;

// The `mutate` function stays in its module (`novium_fuzz::mutate::mutate`)
// to avoid shadowing the `mutate` module name at the crate root.
pub use mutate::{ascii, bytes, MutationEngine};
pub use targets::{
    collective_verdict, fuzz_collective_frame, fuzz_gguf, fuzz_http, fuzz_proto, fuzz_weight_frame,
    gguf_verdict, http_verdict, proto_verdict, run_corpus, weight_verdict, FuzzStats, Verdict,
};
