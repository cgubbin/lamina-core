# Design

## Context

Core0.2.3/current GitHub main is2f12f5fa2a6b52d1a5d4e2067d3c23ec7d5577aa; mode main remains8ca55b8. Actual GitHub refs were fetched read-only into isolated checkouts. No delivered upstream change supplies this operation; independent exterior work is not assumed complete.

`ComplexPlaneState::coupled_pole_residue` is public for ModeJet1 coupled workspaces. `src/backend/coupled/pole.rs` already implements analytic `basis_at`, `matching`, simple-pole factors and source-jump residue. `CoupledWorkspace.retained` and the matching/basis helpers are private. Public driven excitation fields have incoming boundary conditions, not an arbitrary internal source jump, and can be meromorphic at the very pole being normalised.

External crate probes against registry core0.2.3 pass for public fields and the pole API on Transfer4/Scatter4; the latter correctly refuses a non-pole. Negative probes produceE0616 for private retained data andE0599 for the proposed missing source-response method. Source/probe/lock/logs are preserved under delivery/2026-12-06/modal-green. This is a concrete consumer gap, not a request to expose all modal internals.

The parent C05 task2.2 explicitly says to stop and propose the demonstrated upstream extension if access is insufficient. This proposal is prepared for approval; no core production code has been changed.

## Goals / Non-Goals

Goal:one additive value operator sufficient for Green C05's source/field adapters and independent analytic contour reference. Use the existing geometry/material/backend conventions and analytic bases.

Non-goals:raw matching-matrix view; new modal search/normalisation; generic eigensolver; adaptive gauge selection; stable continuation through all thick-stack regimes; magnetic or interface-supported sources; coincident trace/contact conventions; new material/units framework; a mandatory mode or Green dependency in core. Initial operation is coupled Transfer4/Scatter4; scalar physical reductions are validation, not an unsupported claim that this new 4-state method exists on scalar workspaces.

## Decisions

### Minimal public operation

Proposed conceptual signature on the existing retained ModeJet1 coupled state:

```rust
state.coupled_source_jump_response(
    source: CoupledPolePoint,
    observer: CoupledPolePoint,
    jump: [Complex64;4],
) -> Result<CoupledSourceJumpResponse, CoupledSourceJumpError>
```

Reuse the existing finite-layer coordinate type despite its historical name; do not rename or duplicate coordinates for this wrapper. Result owns the tangential state, source/observer association, physical canonical k0/beta values and relative matching margin. State order is `(Ex,Z0Hy,Ey,-Z0Hx)` and depths use cm, as in existing core residue APIs. These are state-jump units, not electric-current moments; Green owns Maxwell's electric-current B map, six-field C map and SI/prefactor conversion.

The result is value-only. Jet/physical-parameter derivative contracts are not added. It does not require a pole count or claim a pole:the matrix must be numerically invertible. Existing residue still separately requiresCount(1), correct spectral seed, one-dimensional nullity and transversality.

### Existing matching algebra

Let L and R be the same analytic outgoing solutions used by core's pole operation. N=[L(zs)|-R(zs)]. With jump t(zs+)-t(zs-)=j, solve N a=-j. For observer below source, t=L(z)a_left; above, t=R(z)a_right. This preserves the existing negative sign in the residue. Do not form an explicit inverse or change the fixed analytic basis.

Use existing small-matrix jet solve and propagation, taking value components for the public result. Evaluate relative matching margin from N's value singular values; initially use the driven four-state64eps exclusion convention with a documented threshold. No user knob to force singular solves is needed for this first operation. Nonfinite propagation, rank-loss and unresolved matching fail explicitly; no fallback to adaptive driven gauges.

Reuse basis_at/matching privately. A wrapper may translate the relevant basis errors into a separate source-response error or retain them as a nested cause; it must not expose pole-only NotAtPole/Count semantics as a prerequisite for off-pole values. Initially refuse equal source/observer points (no source trace is chosen) and all interface points. No contact term belongs in this tangential state-jump operator; physical Green contact accounting remains separate.

### Alternatives rejected for this tranche

- Publishing all retained matrices enlarges core's internal compatibility surface without a need from the concrete consumer.
- Recovering analytic bases by dividing driven transmission amplitudes introduces removable physical-pole/scattering-zero gauges and conditioning obligations not covered by the current C05 specification.
- Reimplementing the Maxwell generator/propagation in Green duplicates core. An independently integrated reference is appropriate for validation, not a replacement production implementation.
- Loosening pole-residue checks to return off-pole values confuses two distinct operations and weakens accepted scientific safeguards.

### Scientific and engineering gates

Independent homogeneous/separable source-jump reference and supported anisotropic fixture; observers on both sides; complex linear superposition and matching-basis covariance. Negative controls detect wrong source sign and an extra conjugation. Initial scaled value tolerance1e-8 with physically declared absolute floors, not relative errors on zero components.

Near-pole offset sweeps and two refined contour radii recover the existing coupled residue at1e-6 scaled or better before roundoff. Reuse accepted coupled fixture and independent reference methodology; do not redefine its denominator. Preserve source/coordinate units and caller branch evidence. Sample-order and split-layer invariance checks, plus Transfer4/Scatter4 agreement where transfer remains reliable.

Failure tests:nonfinite jump, invalid/interface/coincident points, unusable analytic basis and singular matching. Retained residue tests and complete core source/archive suites must pass on the supported compiler matrix. Benchmark one response and a representative contour, recording conditioning and limitations; no production-scale speed gate. Documentation must show an executable caller using only public types.

## Risks / Trade-offs

Analytic basis propagation can lose rank before driven Scatter4 -> preserve its existing refusal envelope rather than claiming a universally stable Green solver. A small matching margin can be a gauge or physical problem -> report numerical evidence, not a pole classification. Near-pole cancellation -> use radius/offset refinement and absolute controls. The proposed wrapper is additive but public -> review names/units/unsupported points before implementation and release it separately before removing any local source patches.

## Migration Plan

After approval, implement on an isolated core branch; no original dirty worktree reset. Submit one focused core PR with retained tests and package evidence. Once merged/published, Green C05 resumes with registry dependencies, physical source/reconstruction adapters and its separate review gate. D08 alpha3 remains the independent real-spectral reference and is not modified to fake complex coordinates.
