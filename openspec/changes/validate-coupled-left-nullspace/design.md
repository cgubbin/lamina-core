# Design

## Context

Released core0.2.4 source27b2e28. The C05 reference slab has vacuum exteriors, epsilon4/mu1 film at k0SI=2.4e6/m, betaSI=3908154.005915595/m, film width nextafter(6e-7,+infinity)m. Existing SVD reports defect2.15e-16, but its U-derived left source row has independent physical outgoing-null defect0.103. Predicted G residue yy0.18996279 differs from the independently continued0.18565858. Adjacent ULP widths pass. The ordinary width/kernel-unit tests therefore did not expose this case.

## Goals / Non-Goals

Restore accurate coupled simple-pole left and right factors or refuse explicitly. Preserve the mathematical denominator/source sign, physical coordinate derivatives, rank/order restrictions and direct response reference. No matrix-exponential/projector/refactoring programme, new API, new normalisation or modal sum.

## Decisions

N v=0 and w N=0. Derive v from the smallest right singular vector of N and derive w as the adjoint of the smallest right singular vector of N-adjoint. Do not use the numerically contaminated U column of N at a near-zero singular value. Retain the existing small4x4 SVD formulation and library, using two right-only decompositions. Check ||Nv||/(sigma_max||v||) and ||wN||/(sigma_max||w||) against the existing1e-8 boundary eligibility budget; nonfinite or excessive residual returns existing NoNullVector. No public error variants/fields or normalisation formula change.

The existing relative_boundary_defect remains the singular-value ratio, not an undisclosed new quantity. Document that actual null-residual guards additionally apply. Existing denominator w N_s v and1e-10 relative transversality exclusion are unchanged. Arbitrary SVD factor phases may change; physical residues remain invariant.

## Validation

Before/after test on three one-ULP neighboring widths, source/observers on both sides and Transfer4/Scatter4. Independently measure scalar Maxwell outgoing-null residual, check actual matching residuals and compare all4x4 source-jump residues with refined contour extraction. Include a synthetic nearly singular complex matrix negative control showing small reported sigma alone does not qualify U. Retain existing dispersive anisotropic residues/rates, count, nullity, double-zero and coordinate-seed tests; run full source/archive/compiler/tooling/lint/docs gates. Measure the additional small-SVD cost using existing pole/source-response benchmark. Correct any inaccurate earlier documentation claim that core uses Pade: actual source uses fixed-degree scaled Taylor; independent references use separately assembled equations/adaptive Taylor or scalar Wronskians.

## Risks / Review Gate

This is a numerical correction after a published release, so preserve the reproducer/archive and submit a focused PR. No arbitrary geometry perturbation, artificial loss or widened tolerance is an acceptable workaround. No automatic new version/publication or Green dependency patch in this package; return for maintainer review. If independent right solves still fail, refuse instead of silently returning an inaccurate residue.
