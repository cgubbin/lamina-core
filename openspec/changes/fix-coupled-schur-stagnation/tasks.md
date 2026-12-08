# Tasks

## 1. Bounded eigensolver recovery

- [x] 1.1 Implement the equivalent scalar-translation retry after the approved bounded initial Schur nonconvergence, with finite/overflow/residual checks; verify all17 captured generators against independent eigenvalues, prompt-convergence bit preservation, small-root and unresolved negative controls. Document the algebraic identity and numerical eligibility with the code.
- [ ] 1.2 Verify existing directional factors, projector, degeneracy, jet and scientific conformance regressions without changing thresholds; record default and optional scalar/compiler evidence and supported numerical limitations.

## 2. Physical rotated dielectric integration qualification

- [x] 2.1 Qualify all12 supplied rotated dielectric modes through both Python field APIs at original accepted roots; compare gauge-aligned full-vector fields and interface residuals against an independently integrated Maxwell or conditioned Transfer4 reference at the fixed design tolerances. Preserve raw evidence and directed interface tests.
- [x] 2.2 Measure exact public-case search and field costs before/after, separating complete enumeration and recovery; document the approved bounded initial budget and any long-fallback cost and avoid claiming a matched MPB comparison.

## 3. Review and delivery

- [ ] 3.1 Prepare focused core and mode dependency PRs with source-pinned qualification, exact supported versions, API compatibility and executable public reproducers; verify full relevant Rust/Python suites and clean packaged builds before requesting review.

## Workflow follow-up

- Follow existing maintainer merge and core/mode publication gates, then verify a fresh registry-only downstream installation.
- Keep lossy coupled support, floating-point isolation and performance improvements separate. Resume Green P05 only after the five consumer issues have been worked through as directed.
