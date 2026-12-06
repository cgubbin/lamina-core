# Design

## Context

Core numerical PR41 is accepted and merged asac59b43; qualification-only maindcee9e8 passed Rust1.85/stable source/archive and tooling gates. Published0.2.3 lacks the additive API. The user authorises publication before C05 consumes it.

## Goals / Non-Goals

Publish0.2.4 with unchanged numerical source, matching registry archive and durable provenance. No new numerical API, convention change, units dependency update or automatic Green release.

## Decisions

Use the established patch versioning policy (previous additive/backwards-compatible0.2.x promotions), a clean isolated clone and focused version PR. Change Cargo version/lock, changelog, public version links and release-associated evidence only. Keep pinned units0.1.1/ref8caef3a. Retain source/archive qualification on Rust1.85/stable and tooling. Merge the authorised version PR only after all required checks; never use admin bypass. The tag publisher runs existing source/archive gates and trusted crates-io environment; do not approve a protected environment on behalf of a required maintainer.

Use explicit source:destination Git refspecs; global push.default=tracking previously redirected a documentation push. Invoke release.sh only from clean reviewed main matching remote. Download registry0.2.4; compare its hash to publisher artifact, inspect .cargo_vcs_info and source commit and verify compiler/publisher evidence. Preserve old0.2.3/alpha3 tuple and all existing checkouts/artifacts.

## Risks / Trade-offs

Publishing is durable. Stop/report protected environment or maintainer approval requirements, preserve unaffected mathematical preparation and do not substitute source patches for the required published dependency. No unresolved versioning decision:0.2.4 is the requested compatible patch increment.

## Migration Plan

After verified publication, update only the C05 candidate Green dependency to exact0.2.4, update its lock and release dependency contract, and retain the existing alpha3 consumer guide/release. Parent C05 remains independently reviewed before a Green release.
