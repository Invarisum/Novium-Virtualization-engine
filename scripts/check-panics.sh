#!/bin/sh
# Guard against newly introduced panicking calls in library code.
#
# Scans every `crates/*/src/**/*.rs` file, ignoring `#[cfg(test)]` sections,
# `mod tests { ... }` modules, `tests.rs` files and comments. Any occurrence of
# `.unwrap()`, `.expect()`, `panic!`, `todo!` or `unimplemented!` that is not a
# documented exception in scripts/panic-allowlist.txt makes the script exit
# non-zero. Intended for CI: the allowlist is the audited baseline, so only NEW
# violations fail the build.

set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

ALLOWLIST="$ROOT/scripts/panic-allowlist.txt"
if [ ! -f "$ALLOWLIST" ]; then
    echo "check-panics: missing $ALLOWLIST" >&2
    exit 2
fi

TMPBASE="${TMPDIR:-/tmp}/novium-check-panics.$$"
VIOLATIONS="$TMPBASE.violations"
ALLOW="$TMPBASE.allow"
REMAINING="$TMPBASE.remaining"
trap 'rm -f "$VIOLATIONS" "$ALLOW" "$REMAINING"' 0 1 2 3 15

: > "$VIOLATIONS"

# For each source file: strip doc/inline comments, then skip test attributes
# and test modules using brace counting, and prefix surviving lines with their
# original line number before pattern matching.
find crates -type f -path '*/src/*.rs' -print | sort | while IFS= read -r file; do
    case "$file" in
        */tests.rs|*/tests/*|*_test.rs) continue ;;
    esac
    awk '
    BEGIN { skip = 0; depth = 0; seen = 0 }
    {
        line = $0
        if (line ~ /^[[:space:]]*\/\//) next
        sub(/\/\/.*$/, "", line)

        if (skip) {
            n = gsub(/\{/, "{", line)
            m = gsub(/\}/, "}", line)
            if (n > 0) seen = 1
            depth += n - m
            if (seen && depth <= 0) { skip = 0; seen = 0; depth = 0 }
            next
        }

        if (line ~ /#\[cfg\(test\)\]/ ||
            line ~ /(^|[[:space:]])(pub[[:space:]]+)?mod[[:space:]]+tests?[[:space:]]*\{/) {
            n = gsub(/\{/, "{", line)
            m = gsub(/\}/, "}", line)
            skip = 1
            depth = n - m
            seen = (n > 0)
            if (seen && depth <= 0) { skip = 0; seen = 0; depth = 0 }
            next
        }

        print NR ":" line
    }
    ' "$file" |
        grep -E '\.(unwrap|expect)\(|panic!|todo!|unimplemented!' |
        while IFS= read -r hit; do
            printf '%s:%s\n' "$file" "$hit"
        done
done >> "$VIOLATIONS"

# Build the fixed-string filter from the allowlist (drop comments/blank lines).
grep -v '^#' "$ALLOWLIST" | grep -v '^[[:space:]]*$' > "$ALLOW" || true

if [ -s "$VIOLATIONS" ] && [ -s "$ALLOW" ]; then
    grep -vF -f "$ALLOW" "$VIOLATIONS" > "$REMAINING" || true
elif [ -s "$VIOLATIONS" ]; then
    cp "$VIOLATIONS" "$REMAINING"
else
    : > "$REMAINING"
fi

if [ -s "$REMAINING" ]; then
    echo "check-panics: new panicking calls in library code:" >&2
    cat "$REMAINING" >&2
    echo >&2
    echo "If a call is genuinely intentional, add a narrow, documented" >&2
    echo "exception to scripts/panic-allowlist.txt (or refactor to '?')." >&2
    exit 1
fi

echo "check-panics: no new violations"
