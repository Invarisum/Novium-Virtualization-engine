#!/usr/bin/env bash
# Build novium-nano for the wasm32-unknown-unknown target.
set -euo pipefail

TARGET="wasm32-unknown-unknown"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v rustup >/dev/null 2>&1; then
  echo "error: rustup was not found on PATH." >&2
  exit 1
fi

if ! rustup target list --installed | grep -qxF "$TARGET"; then
  echo "error: Rust target '$TARGET' is not installed." >&2
  echo "Install it with: rustup target add $TARGET" >&2
  exit 1
fi

cargo build -p novium-nano --target "$TARGET" --release --features wasm

echo "Expected output: target/$TARGET/release/novium_nano.wasm"
