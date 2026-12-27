# Changelog

## Unreleased

- Corrected `drive_copy_file` to use the non-destructive write contract end to
  end. Its provider-owned descriptor no longer advertises destructive-executor
  confirmation, and the runtime accepts both current calls without `confirm`
  and legacy raw calls that still include the obsolete argument.
- Advanced the provider catalog to `google-2026.12.27.2` without changing tool
  identities or the 154-tool risk counts.
- Added `gmail_save_attachment_to_drive`, a bounded server-side transfer that
  moves large Gmail attachment content into Drive without returning attachment
  bytes through the Portal result envelope.
- Advanced the provider catalog to `google-2026.12.27.1` with 154 tools.
- Scoped the Slides thumbnail `mime_type` enum to `slides_get_page_thumbnail`
  so Drive uploads accept standard MIME types such as `video/mp4`.
- Advanced the provider catalog to `google-2026.11.24.1` without changing tool
  identities, risk classes, or confirmation behavior.

## 2026-10-26

- Added agent-ready Gmail one-click unsubscribe preview and confirmed execution tools.
- Bound execution to an explicitly selected Gmail profile and message, verified DKIM coverage of both RFC 8058 headers, pinned the public HTTPS destination, disabled redirects/retries, and redacted personalized URLs and tokens from all results and errors.
- Advanced the provider catalog to `google-2026.10.26.1` with 153 tools.

All notable public releases are documented here.

## 2026-10-17

- Added optional conference data, conference data version, and attendee update
  delivery controls to `calendar_create_event`.
- Automatically sends `conferenceDataVersion=1` when conference creation is
  requested and preserves Google conference links and entry points in output.
- Advanced the provider catalog to `google-2026.10.17.1` without changing any
  native tool identity, risk class, or confirmation behavior.

## 1.0.3 — 2026-08-31

- Added decoded-byte pagination to `gmail_get_attachment` through `offset` and
  `chunk_bytes`, with explicit continuation metadata on every content page.
- Kept the existing total-download and provider-response limits while ensuring
  attachment content pages remain below the normalized MCP output boundary.
- Advanced the provider catalog to `google-2026.08.31.1` without changing any
  native tool identity, canonical name, alias, risk class, or confirmation.

## 1.0.2 — 2026-08-19

- Updated the deterministic runtime lock from `cryptography` 49.0.0 to 50.0.0.
- Added a frozen 151-tool compatibility projection and corrected the documented
  descriptor hash for the current source contract.
- No native tool identity, canonical name, or compatibility alias changed.
- Preserved the historical `v1.0.1` tag and image aliases; this version is the
  collision-free immutable release candidate for the protected source.

## 1.0.1 — 2026-07-18

- Made first-release bootstrapping compatible with a clean source repository
  that remains private until its package and release gates pass.
- Added SHA-256 checksums for the wheel and source archive to every GitHub
  Release.
- Kept BuildKit SBOM and OCI provenance generation mandatory for every
  published image while enabling GitHub-hosted attestations only when the
  repository is public and that platform feature is available.
- Removed hard-coded package-version assertions from CI so the built wheel is
  always checked against the current `pyproject.toml` version.
- Standardized the GitHub Release title on the `MADPANDA3D` company name.
- Preserved `v1.0.0` as an immutable unsuccessful pre-publication candidate;
  it failed before any container image or GitHub Release was published.
- No MCP tool, risk, tier, authentication, or provider behavior changed.

## 1.0.0 — 2026-07-18

- Established a clean public source root for the Python 3.12/3.13 FastMCP
  server.
- Published the exact 151-tool contract: 144 agent-ready, five legacy, and two
  hidden tools under catalog `google-2026.07.18.2`.
- Added five standard local navigation tools for configuration, discovery,
  endpoint coverage, and exact tool-reference lookup.
- Added startup-selected `standalone` and `portal` access modes with no
  unauthenticated mode.
- Kept Google OAuth credentials request-scoped through three BYOK headers in
  both access modes.
- Added fingerprint-bound Gmail send-signature enforcement and a hidden,
  fingerprint-only preflight helper that never returns signature HTML.
- Fixed the advanced raw surface to bounded, non-retried GET/HEAD-only reads
  and enforced confirmation for all 44 state-destructive tools, five billable
  Maps reads, and six additional confirmation-bearing writes.
- Added bounded batch and provider-fan-out controls plus streamed, metadata-first
  Gmail attachment retrieval.
- Documented the 13 provider families, risk tiers, endpoint coverage,
  deployment, Portal integration, security model, provenance, support,
  contribution process, and trademark boundary.
- Added hardened container and provider-free verification guidance without
  publishing production topology, credentials, or pre-release image claims.
