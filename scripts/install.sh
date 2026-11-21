#!/usr/bin/env bash
# Build a release nve binary and install it to ~/.local/bin.
set -euo pipefail

INSTALL_DIR="${NVE_INSTALL_DIR:-$HOME/.local/bin}"
BIN_NAME="nve"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found; install Rust stable from https://rustup.rs" >&2
  exit 1
fi

echo "==> Building release binary ($BIN_NAME)..."
cargo build --release --locked -p novium-virt-cli

SRC="target/release/$BIN_NAME"
if [[ ! -f "$SRC" ]]; then
  echo "error: expected binary not found at $SRC" >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
install -m 0755 "$SRC" "$INSTALL_DIR/$BIN_NAME"
echo "==> Installed $BIN_NAME to $INSTALL_DIR/$BIN_NAME"

case ":$PATH:" in
  *":$INSTALL_DIR:"*)
    echo "==> $INSTALL_DIR is already on PATH."
    ;;
  *)
    echo "==> Add this to your shell profile to use nve from anywhere:"
    echo "    export PATH=\"$INSTALL_DIR:\$PATH\""
    ;;
esac

"$INSTALL_DIR/$BIN_NAME" --help >/dev/null 2>&1 || true
echo "==> Done. Run '$INSTALL_DIR/$BIN_NAME --help' to get started."
