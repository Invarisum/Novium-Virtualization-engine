# Semantic Versioning Policy

NVE follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
A version `MAJOR.MINOR.PATCH` increments as follows:

- **MAJOR** — incompatible changes to any Stable interface (HTTP API shape,
  binary `NVP1` framing, C ABI, or CLI contract).
- **MINOR** — backward-compatible functionality added to a Stable interface,
  or promotion of a Beta interface to Stable.
- **PATCH** — backward-compatible bug fixes only.

Tags use the form `vMAJOR.MINOR.PATCH` (for example `v1.0.0`) and trigger the
release workflow, which verifies fmt/clippy/tests, builds release binaries for
Linux, Windows and macOS, and publishes a GitHub Release with the artifacts.

## API Stability Levels

Each public interface carries one of three stability levels. The level
determines what kind of change is allowed without a major version bump.

| Level | Meaning | Allowed changes |
| ----- | ------- | --------------- |
| **Stable** | Production-supported contract. | Backward-compatible additions only. Removal or incompatible change requires a major version. |
| **Beta** | Feature-complete but still evolving. | Incompatible changes allowed in a minor release, with a deprecation cycle where practical. |
| **Experimental** | Subject to change or removal at any time. | Any change in any release. Not covered by semver guarantees. |

Current status of NVE interfaces:

| Interface | Stability |
| --------- | --------- |
| HTTP routes `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/health`, `/ready`, `/metrics` | Stable |
| HTTP routes `/v1/embeddings`, `/v1/messages`, `/v1/rerank`, `/build`, `/shutdown` | Beta |
| WebSocket `/ws`, binary `NVP1` protocol | Beta |
| C ABI (`include/novium_virt.h`) | Beta |
| `nve` CLI subcommands and flags | Beta |
| Rust crate public APIs (`novium-virt-*`) | Beta |
| Device Fusion, context fabric, replay, slice compiler, nano/WASM backend, transport link profiles | Experimental |
| Accelerator backends and kernel micro-tuning knobs | Experimental |

The presence of an endpoint or field does not by itself make it Stable; only
interfaces listed as Stable above are covered by the compatibility guarantee.
New interfaces enter as Experimental or Beta and are promoted through a minor
release.

## Compatibility Rules

Within a major version:

- Existing Stable HTTP routes keep their paths, methods, request field names,
  and response shapes. New optional request fields and new response fields may
  be added (clients must ignore unknown fields).
- The typed error envelope (`error.message`, `error.type`, `error.code`,
  `error.request_id`) and the `X-Request-Id` header remain unchanged.
- The `NVP1` frame header layout (`magic`, `type:u16`, `length:u32`) remains
  fixed; new message types may be added.
- Resource-limit defaults may be tightened only in a patch release when
  required to fix a security issue, and will be documented in the changelog.

## Deprecation Process

When a Stable or Beta interface must be removed or changed incompatibly:

1. **Announce.** Mark the interface as deprecated in the docs and add a
   `Deprecated` entry to `CHANGELOG.md` under **Unreleased**, including the
   replacement and the target removal version.
2. **Warn at runtime where possible.** Deprecated HTTP request fields or CLI
   flags emit a warning response/header; deprecated Rust items use
   `#[deprecated]`.
3. **Support window.** A deprecated interface remains functional for at least
   one full minor release (two minor releases for Stable interfaces).
4. **Remove.** Removal happens only in a version that permits it under the
   stability table above — a major release for Stable interfaces, a minor
   release for Beta interfaces. Experimental interfaces may be removed without
   notice.
5. **Document.** The removal is recorded under `Changed` / `Removed` in the
   changelog for that release.

Security fixes are exempt from the deprecation window when keeping a deprecated
interface would leave a vulnerability exploitable; in that case the change is
shipped as a patch release with an explicit changelog note.
