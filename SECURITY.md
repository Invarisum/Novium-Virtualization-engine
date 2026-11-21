# Security Policy

The Novium Virtualization Engine (NVE) team takes security seriously. This
document describes which versions receive security fixes, how to report a
vulnerability privately, what to expect after you report one, and our
disclosure policy.

## Supported Versions

Security fixes are provided for the latest minor release line and the most
recent prior minor line. Development (`main`) always receives fixes first.

| Version | Supported |
| ------- | --------- |
| 1.0.x   | ✅ |
| < 1.0   | ❌ |

Only releases that carry a `v*` Git tag and a published GitHub Release are
supported. Untagged commits, forks, and locally built binaries are not.

## Reporting a Vulnerability

**Do not open a public GitHub issue for a suspected vulnerability.** Public
issues expose exploit details before a fix exists.

Report privately using GitHub's private vulnerability reporting:

1. Navigate to the repository's **Security** tab.
2. Choose **Report a vulnerability** ("Advisories" → "New draft security
   advisory").
3. Fill in the advisory form with:
   - affected version / commit,
   - component (e.g. `novium-virt-serve`, `novium-virt-kernel`, `nve` CLI),
   - steps to reproduce or a proof of concept,
   - impact assessment (confidentiality, integrity, availability),
   - any suggested remediation.
4. Submit the draft advisory. It is visible only to maintainers until published.

If private reporting is unavailable for your repository, contact the security
maintainer privately using the addresses below. Please encrypt sensitive
proof-of-concept material to the maintainer's PGP key (fingerprint listed in
the security contact section) when possible.

### What to include

- A clear description of the flaw and its impact.
- Exact versions, OS, toolchain, and hardware (including accelerator) details.
- Minimal reproduction steps or a small proof of concept.
- Whether the issue is exploitable remotely and whether authentication is
  required.

The more detail you provide, the faster we can triage the report.

## Response SLA

These are target service levels for reports submitted through the private
advisory channel:

| Stage | Target (business days) |
| ----- | ---------------------- |
| Acknowledge receipt | 2 |
| Initial triage / severity assessment | 5 |
| Status update (ongoing investigations) | every 7 |
| Fix or mitigation for confirmed critical issues | 7 |
| Fix or mitigation for confirmed high/medium issues | 30 |
| Coordinated public disclosure | after a fix is released |

If we cannot meet an SLA we will tell you why and give you a revised timeline.
Critical issues that are actively exploited are prioritized above all other
work.

## Disclosure Policy

We follow **coordinated (responsible) disclosure**:

- We will keep your report confidential and will not disclose your identity
  without your consent.
- We will work with you to validate the issue, agree on a severity, and
  develop a fix.
- We ask that you give us a reasonable window (normally up to 90 days for
  non-critical issues, shorter for actively exploited critical issues) to
  ship a fix before public disclosure.
- When a fix is ready we will publish a GitHub Security Advisory, credit you
  (unless you prefer to remain anonymous), and reference the advisory from the
  release notes / `CHANGELOG.md`.
- We will not pursue legal action against researchers who follow this policy,
  act in good faith, avoid privacy violations, and do not destroy data or
  degrade service availability.

Please do not access, modify, or destroy data that is not your own, and do not
run denial-of-service or social-engineering tests against production systems.

## Security Contacts

- GitHub: use the repository's **Security** tab → **Report a vulnerability**.
- Email: `security@novium.dev` (placeholder — replace with a monitored inbox
  before publishing this repository).
- Security maintainer: `@Invarisum` (GitHub).
- PGP fingerprint: `PLACEHOLDER — publish a dedicated security key before
  going public`.

Security-related questions that are **not** vulnerability reports (for
example, hardening guidance) may be raised in a public discussion or issue.
