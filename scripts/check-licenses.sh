#!/usr/bin/env bash
# Verify that the repository has a root Apache-2.0 LICENSE and that every
# crate declares a compatible license (directly or via workspace inheritance).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

fail=0

# 1. Root LICENSE must exist and be the Apache License 2.0.
if [[ ! -f LICENSE ]]; then
  echo "error: root LICENSE file is missing" >&2
  fail=1
elif ! grep -q 'Apache License' LICENSE || ! grep -q 'Version 2.0, January 2004' LICENSE; then
  echo "error: root LICENSE does not look like the Apache License 2.0" >&2
  fail=1
else
  echo "ok: root LICENSE is Apache-2.0"
fi

# 2. Workspace must declare the license for inheritance.
workspace_license=""
if [[ -f Cargo.toml ]]; then
  workspace_license="$(grep -E '^[[:space:]]*license[[:space:]]*=' Cargo.toml | head -n1 || true)"
fi
if [[ -z "$workspace_license" ]]; then
  echo "error: Cargo.toml has no [workspace.package] license declaration" >&2
  fail=1
elif ! grep -q 'Apache-2.0' <<<"$workspace_license"; then
  echo "error: workspace license is not Apache-2.0: $workspace_license" >&2
  fail=1
else
  echo "ok: workspace license is Apache-2.0"
fi

# 3. Each crate's Cargo.toml must declare a license directly or inherit it.
found=0
while IFS= read -r manifest; do
  found=$((found + 1))
  rel="${manifest#$REPO_ROOT/}"
  if grep -Eq '^[[:space:]]*license[[:space:]]*=' "$manifest"; then
    if grep -E '^[[:space:]]*license[[:space:]]*=' "$manifest" | grep -q 'Apache-2.0'; then
      echo "ok: $rel declares Apache-2.0"
    else
      echo "error: $rel declares a non-Apache license" >&2
      fail=1
    fi
  elif grep -Eq '^[[:space:]]*license\.workspace[[:space:]]*=[[:space:]]*true' "$manifest"; then
    echo "ok: $rel inherits workspace license"
  else
    echo "error: $rel has no license or license.workspace declaration" >&2
    fail=1
  fi
done < <(find "$REPO_ROOT/crates" -name Cargo.toml -type f | sort)

if [[ "$found" -eq 0 ]]; then
  echo "error: no crate Cargo.toml files found under crates/" >&2
  fail=1
fi

if [[ "$fail" -ne 0 ]]; then
  echo "FAILED: license check found problems" >&2
  exit 1
fi

echo "PASSED: all crates are Apache-2.0 licensed"
