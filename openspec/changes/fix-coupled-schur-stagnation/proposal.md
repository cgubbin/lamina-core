# Proposal

## Why

Public rotated dielectric mode enumeration succeeds but three supplied modes cannot reconstruct fields because the coupled backend's Schur eigensolver exhausts its iteration budget. Seventeen captured failed generators have separated, independently reproducible eigenvalues; the error does not indicate physical defectivity.

## What Changes

- Add a bounded eigensolver recovery path for a failed Schur decomposition using an algebraically equivalent scalar translation, undoing that translation in returned roots.
- Preserve the promptly converged decomposition path and all directional flux, factorisation and projector safeguards.
- Qualify the exact captured generators and public rotated dielectric fields using independent references; retain explicit failures if recovery is unresolved.

## Capabilities

### New Capabilities

- `coupled-directional-eigensolve`: qualified recovery from numerical Schur stagnation without perturbing the physical Maxwell operator.

### Modified Capabilities

None. Existing physical field, characteristic, sheet and projector conventions remain authoritative.

## Impact

Target lamina-core coupled split, pinned71598b0/core0.2.6, with lamina-mode/lamina-py0.4.0 integration validation. No automatic Transfer4 fallback, geometry truncation, tolerance relaxation, lossy-search extension or public signature change. A later dependency/release PR delivers the fix downstream after review.
