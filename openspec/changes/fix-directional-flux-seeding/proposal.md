# Proposal

## Why

GREEN.C01 reproduced a core defect: Scatter4 refuses a uniform vacuum layer at normal incidence as `DefectiveLayer`. The directional groups are separated; a fixed inverse-iteration seed is orthogonal to the backward eigenspace and returns the wrong flux sign.

## What Changes

- Make real-root flux classification independent of overlap with one fixed seed.
- Preserve the existing shifted inverse iteration, flux metric, grouping conventions and polynomial/projector formulation.
- Add public matched-layer and internal directional regressions, with the original seed as a negative control.
- Validate the existing core suite and the four-backend Green reductions against the isolated fix.

## Capabilities

### New Capabilities

- `planar-direction-classification`: robust bounded-matrix real-root direction classification within separated forward/backward groups.

### Modified Capabilities

None. No modal API, branch convention or scientific acceptance threshold changes.

## Impact

Focused core implementation/test patch in an isolated branch based on main `16480c4d85f204ae3ec14f3a09ceea25bef99c85`. Existing dirty/development repositories remain untouched. The user explicitly requested a core PR. No package version, automatic merge or publication is included. Green consumes the patched tuple for validation only until integration/release is reviewed.
