# Design

## Context

GREEN.C01 added homogeneous exterior segments to source-to-port substacks.
Registry core 0.2.2 and current main use the same real-root flux helper in
`backend/coupled/split.rs`. At normal incidence, a vacuum generator has
two repeated roots +k0 and two -k0, separated by 2 k0. The all-ones seed
is entirely in the positive-flux subspace, so inverse iteration never
reaches the negative-flux subspace, even when shifted near -k0.

## Goals / Non-Goals

**Goals:** Fix this demonstrated classifier defect with a bounded small-matrix
change and preserve all numerical conventions and typed eligibility checks.

**Non-Goals:** Replacing polynomial/Bézout projectors, changing scattering
elimination, broad mode work, new physical support or tolerance relaxation.

## Decisions

- Apply the existing two shifted inverse iterations to a complete coordinate
  seed set, solving matrix right-hand sides with one reused LU factorisation.
  Select the largest resulting column norm, then normalise before evaluating
  the existing Hermitian flux form. A coordinate set cannot all be orthogonal
  to a nonzero target subspace; the old single-seed blind spot is removed.
- Keep the shift, real-root tolerance, direction sign and spectral group size
  unchanged. Do not silently switch backend or add numerical absorption.
- Validate a public source-free matched vacuum-layer example independently
  against exact propagation and Transfer4. Include matched epsilon=mu cases,
  internal scalar/coupled generator regressions and the old seed negative control.
- Re-run the full relevant core suite and the Green consumer reductions on a
  separately pinned patched tuple. Keep red baseline, patch, logs and commit IDs.

## Risks / Trade-offs

- More right-hand sides per real root -> reuse a single LU and measure representative
  classification/driven workloads. No broad performance claim follows from suite time.
- Existing nonnormal, near-cutoff and subspace limitations remain -> retain all
  original refusal mechanisms and explicitly bound the correction's claim.
- A repeated directional eigenspace may still require subspace interpretation ->
  do not assign individual mode identities or infer full spectral completeness.

## Migration Plan

No public API or version change. Open a reviewable core PR as requested, with the
OpenSpec change and exact validation evidence. Do not merge, publish or alter the
original development checkout. Green's registry baseline stays pinned until a
reviewed integration/release decision replaces it.
