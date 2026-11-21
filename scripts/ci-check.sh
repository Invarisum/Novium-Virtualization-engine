#!/usr/bin/env bash
# Local aggregate of the extended quality gates. Runs each check in order and
# exits immediately on the first failure so a developer sees the root cause.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

step() {
  printf '\n==> %s\n' "$1"
}

step "cargo fmt --all -- --check"
cargo fmt --all -- --check

step "cargo clippy (correctness + suspicious)"
cargo clippy --workspace --all-targets -- \
  -D clippy::correctness \
  -D clippy::suspicious \
  -A clippy::approx_constant

step "cargo test --workspace --all-targets"
cargo test --workspace --all-targets

step "sh scripts/check-panics.sh"
sh scripts/check-panics.sh

step "bash scripts/check-licenses.sh"
bash scripts/check-licenses.sh

printf '\nAll quality checks passed.\n'
