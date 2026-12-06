# Design

## Context

Core main e11cb20 contains PR39; main Rust 1.85/stable conformance and release tooling checks pass. Registry 0.2.2 predates that fix. Publishing is tag-triggered and validates source plus registry-only extracted archive before acquiring a trusted publishing token.

## Goals / Non-Goals

Publish core 0.2.3 via existing automation. No numerical/API/convention changes or other packages.

## Decisions

Use an isolated clean checkout, retain pinned units 8caef3a, update only version/lock/changelog plus this OpenSpec record, run focused local metadata tests and source checks, obtain CI on a version PR, merge after required checks, then invoke release.sh 0.2.3 on matching reviewed main. The user's explicit publication request authorises this promotion; preserve all evidence locally.

## Risks / Trade-offs

Publication is durable: verify the tag version, unchanged numerical diff and actual registry artifact. CI/environment approval failures must be reported explicitly, never bypassed. No new tests are required for metadata changes; retain existing scientific and package gates.

## Migration Plan

After registry publication, record commit/tag/workflow/version and checksum. Update programme status; rebuilding Green against this package is a subsequent integration task.
