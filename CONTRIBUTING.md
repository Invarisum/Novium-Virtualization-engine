# Contributing to Novium Virtualization Engine

Thanks for your interest in improving NVE. This document covers local setup,
the required development workflow, pull-request conventions, and the
commit-signing / DCO requirements.

## Development Setup

### Prerequisites

- **Rust stable** — the workspace pins the `stable` channel in
  `rust-toolchain.toml`. Install via [rustup](https://rustup.rs). `rustup`
  will honor the pin automatically when you enter the repository.
- **C++17 toolchain** — the `cxx/` FFI shims are built with CMake. Install
  CMake and a C++17 compiler for your platform.
- **MinGW (Windows only)** — the Windows test toolchain requires MinGW's
  `dlltool` for some build scripts (e.g. `aism_exports.def` handling). Install
  MSYS2 with the `ucrt64` toolchain and add it to `PATH`:

  ```powershell
  $env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
  ```

- **Optional accelerator SDKs** — CUDA / ROCm / Metal / oneAPI toolkits are not
  required: backends load their libraries at runtime and have verified host
  fallbacks. Install CUDA 12.9 only when building the multi-arch fatbin
  (`make -C cxx/cuda`) or changing device kernels. Hardware validation on the
  corresponding accelerator is recommended for backend changes.

Clone and verify the setup:

```powershell
git clone <repository-url> "Novium Virtualization engine"
cd "Novium Virtualization engine"
cargo --version
cargo run -p novium-virt-cli -- mesh
```

## Development Workflow

Before opening a pull request, run the same checks CI runs:

```powershell
# Format (must be clean)
cargo fmt --all

# Lints (correctness and suspicious lints are errors in CI)
cargo clippy --workspace --all-targets -- `
  -D clippy::correctness -D clippy::suspicious -A clippy::approx_constant

# Tests (Linux/macOS: cargo test --workspace --all-targets)
cargo test --workspace --all-targets
```

Notes:

- Keep `rustfmt` defaults; do not hand-format around it.
- Clippy style and performance lints are reported but non-blocking because
  low-level kernel code uses wide signatures and manual block arithmetic by
  design. **Correctness and suspicious lints are blocking.**
- Add or update unit tests alongside behavior changes. Integration tests live
  under `crates/*/tests/`.
- Do not commit model weights, binaries, or other large artifacts — see
  `.gitignore`.

## Pull Request Conventions

- Base your branch on `main` and keep it focused on one change.
- Use a descriptive title, e.g. `serve: add request-id to error envelope`.
- In the description, explain **why**, not just **what**, and link any related
  issue.
- Update `CHANGELOG.md` under **Unreleased** for user-visible changes and
  `docs/API.md` for endpoint changes.
- All CI checks (fmt, clippy, Linux/Windows tests, macOS build) must pass.
- PRs are reviewed by the owners listed in `.github/CODEOWNERS`.
- Keep commits atomic and written in the imperative mood.

## Commit Signing (Required)

Every commit must carry a valid Git signature (GPG or SSH). This repository's
history is fully signed and we enforce the same standard going forward.

Configure signing once:

```powershell
# GPG
git config --global user.signingkey <YOUR_KEY_ID>
git config --global commit.gpgsign true

# ...or SSH
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
git config --global commit.gpgsign true
```

Create signed commits with `git commit -S -m "..."`. Verify your own commits
with `git log --show-signature -1`. A PR containing unsigned commits will not
be merged.

### Developer Certificate of Origin (DCO)

By contributing you certify the DCO: you have the right to submit your
contribution under the project's Apache-2.0 license. Add a sign-off to every
commit:

```powershell
git commit -S -s -m "serve: add request-id to error envelope"
```

This appends `Signed-off-by: Your Name <you@example.com>`. Use your real name
and a valid email address.

## Testing Expectations

- New features require unit tests; bug fixes require a regression test that
  fails before the fix.
- Public API changes should include integration tests (for HTTP routes, see
  `crates/novium-virt-serve/tests/http_integration.rs`).
- Benchmarks live in `crates/novium-virt-kernels/benches/`; run them with
  `cargo bench -p novium-virt-kernels` when touching hot-path kernels.
- Tests must be deterministic and must not depend on external hardware or
  network access. Native backends must keep their host fallbacks working.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License, Version 2.0](LICENSE). Run `scripts/check-licenses.sh`
(CI) to verify that every crate declares an Apache-2.0 license.
