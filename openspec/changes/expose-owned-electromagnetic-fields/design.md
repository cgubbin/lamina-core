# Design

## Context

`ElectromagneticFields<V>` already owns separate private electric/magnetic vectors and exposes `into_parts`. Its internal constructor is private. The shared `map_vectors` operation is insufficient for independently replacing E and H without relying on its closure call order.

## Goals / Non-Goals

Expose symmetric owned construction. Do not add a solver, validation policy, unit conversion or normalisation.

## Decisions

Add `from_parts(V,V) -> Self`; retain the internal constructor and all existing callers. The generic container cannot certify units or arbitrary V shapes, so document those caller obligations. Release 0.2.6 as an additive API under the existing independent-version policy.

## Risks / Trade-offs

Callers can construct nonphysical fields, as with other mathematical value containers. Documentation must not imply Maxwell qualification. Existing numerics are untouched and remain covered by the conformance and bit-preservation suite.

## Migration Plan

No existing source changes required. Run full core tests, normal CI including Rust 1.85, package checks and registry verification before consuming the new published API in mode.
