//! Build-time provenance for the Novium Virtualization Engine.
//!
//! Gathers git metadata (revision, branch, describe string, dirty state) and a
//! build timestamp, then exposes them to the crate via `cargo:rustc-env` so no
//! git binary or repository is required at runtime. Every git operation is
//! best-effort: a missing git installation, a repository without commits, or
//! any other failure degrades to safe defaults rather than failing the build.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const UNKNOWN: &str = "unknown";

fn main() {
    println!("cargo:rerun-if-changed=../../.git/HEAD");
    println!("cargo:rerun-if-env-changed=NOVIUM_GIT_SHA");
    println!("cargo:rerun-if-env-changed=SOURCE_DATE_EPOCH");

    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from);
    // The manifest lives at <workspace>/crates/novium-virt-build-info, so the
    // workspace root (and its .git directory) is two levels up.
    let workspace_root: Option<PathBuf> = manifest_dir
        .as_ref()
        .map(|dir| dir.join("..").join(".."));

    let sha = env_override("NOVIUM_GIT_SHA")
        .or_else(|| run_git(&["rev-parse", "HEAD"], workspace_root.as_deref()))
        .unwrap_or_else(|| UNKNOWN.to_string());

    let branch = env_override("NOVIUM_GIT_BRANCH")
        .or_else(|| {
            run_git(
                &["rev-parse", "--abbrev-ref", "HEAD"],
                workspace_root.as_deref(),
            )
        })
        .unwrap_or_else(|| UNKNOWN.to_string());

    let describe = env_override("NOVIUM_GIT_DESCRIBE")
        .or_else(|| {
            run_git(
                &["describe", "--tags", "--always", "--dirty"],
                workspace_root.as_deref(),
            )
        })
        .unwrap_or_else(|| UNKNOWN.to_string());

    let dirty = match env_override("NOVIUM_GIT_DIRTY") {
        Some(v) => v == "1" || v.eq_ignore_ascii_case("true"),
        None => is_dirty(workspace_root.as_deref()),
    };

    let timestamp = env_override("NOVIUM_BUILD_TIMESTAMP")
        .unwrap_or_else(build_timestamp);

    let target = env::var("TARGET").unwrap_or_else(|_| UNKNOWN.to_string());

    println!("cargo:rustc-env=NOVIUM_GIT_SHA={sha}");
    println!("cargo:rustc-env=NOVIUM_GIT_BRANCH={branch}");
    println!("cargo:rustc-env=NOVIUM_GIT_DESCRIBE={describe}");
    println!("cargo:rustc-env=NOVIUM_GIT_DIRTY={}", u8::from(dirty));
    println!("cargo:rustc-env=NOVIUM_BUILD_TIMESTAMP={timestamp}");
    println!("cargo:rustc-env=NOVIUM_BUILD_TARGET={target}");
}

/// Honor an explicit environment override when provided and non-empty.
fn env_override(name: &str) -> Option<String> {
    match env::var(name) {
        Ok(v) if !v.trim().is_empty() => Some(v.trim().to_string()),
        _ => None,
    }
}

/// Run a git subcommand in `dir`, returning trimmed stdout on success only.
fn run_git(args: &[&str], dir: Option<&Path>) -> Option<String> {
    let mut cmd = Command::new("git");
    cmd.args(args);
    if let Some(dir) = dir {
        cmd.current_dir(dir);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

/// `true` when git reports any working-tree changes; `false` on any failure.
fn is_dirty(dir: Option<&Path>) -> bool {
    match run_git(&["status", "--porcelain"], dir) {
        Some(status) => !status.is_empty(),
        None => false,
    }
}

/// ISO-8601 UTC timestamp. `SOURCE_DATE_EPOCH` (seconds since the Unix epoch)
/// wins when set and valid, enabling reproducible builds; otherwise the
/// current system time is used. All formatting uses `std` only.
fn build_timestamp() -> String {
    let secs = match env::var("SOURCE_DATE_EPOCH")
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
    {
        Some(secs) => secs,
        None => SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0),
    };
    format_epoch(secs)
}

fn format_epoch(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let seconds_of_day = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = seconds_of_day / 3600;
    let minute = (seconds_of_day % 3600) / 60;
    let second = seconds_of_day % 60;
    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
    )
}

/// Convert a count of days since 1970-01-01 into a (year, month, day) tuple.
/// Adapted from Howard Hinnant's civil_from_days algorithm; valid for the full
/// range of `i64` days and requires no external date/time crate.
fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    const Z_OFFSET: i64 = 719_468;
    const ERA_LEN: i64 = 146_097;
    const ERA_NEG_ADJ: i64 = 146_096;

    let z = days_since_epoch + Z_OFFSET;
    let era = if z >= 0 { z } else { z - ERA_NEG_ADJ } / ERA_LEN;
    let doe = z - era * ERA_LEN; // [0, 146_096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / ERA_NEG_ADJ) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = mp + if mp < 10 { 3 } else { -9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d)
}
