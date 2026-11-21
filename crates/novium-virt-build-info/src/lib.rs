//! Build provenance for the Novium Virtualization Engine.
//!
//! Git metadata and the build timestamp are baked into the binary at compile
//! time by `build.rs`, so querying [`BUILD_INFO`] never shells out to git and
//! works in stripped-down deployment environments.

use serde::{Deserialize, Serialize};

/// Immutable snapshot of the information describing how this binary was built.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildInfo {
    /// Crate version (`CARGO_PKG_VERSION`).
    pub version: &'static str,
    /// Full commit SHA, or `"unknown"` when unavailable at build time.
    pub git_sha: &'static str,
    /// Branch name, or `"unknown"` when unavailable (e.g. detached HEAD).
    pub git_branch: &'static str,
    /// `git describe --tags --always --dirty` output.
    pub git_describe: &'static str,
    /// Whether the working tree had uncommitted changes at build time.
    pub dirty: bool,
    /// ISO-8601 UTC build timestamp (respects `SOURCE_DATE_EPOCH`).
    pub build_timestamp: &'static str,
    /// Compilation target triple.
    pub target: &'static str,
}

const fn const_dirty(v: Option<&'static str>) -> bool {
    match v {
        Some(s) => {
            let b = s.as_bytes();
            b.len() == 1 && b[0] == b'1'
        }
        None => false,
    }
}

/// The build information captured for this binary.
pub const BUILD_INFO: BuildInfo = BuildInfo {
    version: env_or(option_env!("CARGO_PKG_VERSION"), "unknown"),
    git_sha: env_or(option_env!("NOVIUM_GIT_SHA"), "unknown"),
    git_branch: env_or(option_env!("NOVIUM_GIT_BRANCH"), "unknown"),
    git_describe: env_or(option_env!("NOVIUM_GIT_DESCRIBE"), "unknown"),
    dirty: const_dirty(option_env!("NOVIUM_GIT_DIRTY")),
    build_timestamp: env_or(option_env!("NOVIUM_BUILD_TIMESTAMP"), "unknown"),
    target: env_or(option_env!("NOVIUM_BUILD_TARGET"), "unknown"),
};

/// `Option::unwrap_or` is not const-stable on all supported toolchains, so use
/// an explicit match to keep `BUILD_INFO` a true `const`.
const fn env_or(value: Option<&'static str>, fallback: &'static str) -> &'static str {
    match value {
        Some(value) => value,
        None => fallback,
    }
}

/// Return at most the first 12 hex characters of the commit SHA.
///
/// Stays boundary-safe even if a custom SHA override contains non-ASCII text.
pub fn short_sha() -> &'static str {
    let sha = BUILD_INFO.git_sha;
    let mut end = sha.len().min(12);
    while end > 0 && !sha.is_char_boundary(end) {
        end -= 1;
    }
    &sha[..end]
}

/// Human-readable one-line summary, e.g.
/// `nve 0.1.0 (abc1234 dirty, main, 2026-11-17T12:34:56Z)`.
pub fn display() -> String {
    let dirty = if BUILD_INFO.dirty { " dirty" } else { "" };
    format!(
        "nve {} ({}{}, {}, {})",
        BUILD_INFO.version,
        short_sha(),
        dirty,
        BUILD_INFO.git_branch,
        BUILD_INFO.build_timestamp
    )
}
