# Proposal

## Why

Physical C05 validation reproduced an upstream core0.2.4 defect: a one-ULP film-width perturbation can produce a10% erroneous left null row and a2.3% electric-residue error while the reported singular-value defect remains2.2e-16. Off-pole responses and independent analytic residues remain consistent. This concrete downstream blocker justifies reopening only coupled residue factor extraction.

## What Changes

- Reproduce the slab/ULP case with measured left/right matching residuals and independent source-response residue validation.
- Obtain each null direction from a checked right-singular-vector solve (N and its adjoint), avoiding inaccurate U columns at a nearly zero singular value.
- Check both actual null residuals before evaluating the unchanged simple-pole denominator.
- Retain public signatures, units, Count/seed/nullity/transversality conventions and all direct source/driven algorithms.

## Capabilities

### Modified Capabilities

- `modal-pole-normalization`: require actual coupled left/right null residual checks in addition to singular-value/rank evidence.

## Impact

Core private coupled pole factors and targeted tests/docs only; no new dependencies or public API. Green remains on published0.2.4 with its physical acceptance gate blocked. Submit a focused core PR for review; a subsequent patch release requires the normal maintainer/publication gate rather than silently patching Green or republishing0.2.4.
