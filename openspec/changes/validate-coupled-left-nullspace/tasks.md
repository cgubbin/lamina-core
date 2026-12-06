# Tasks

## 1. Bounded coupled null-space correction

- [x] 1.1 Reproduce the released0.2.4 one-ULP slab failure with independent outgoing/matching residuals; preserve a failing regression, source revisions and physical C05 evidence.
- [x] 1.2 Obtain and check left/right null directions without the inaccurate U-column path; verify unchanged count/seed/nullity/transversality checks, independent contour/near-pole agreement and ULP/backend cases; document limits and mathematical conventions.
- [ ] 1.3 Run full supported source/archive/compiler, strict lint/docs/tooling qualification, record pole-path performance and submit a focused core PR for review before a subsequent release or Green dependency change.

## Workflow follow-up

- After maintainer acceptance, follow a separately authorised patch publication gate and resume C05 using only the published dependency. Preserve0.2.4 and alpha3 as immutable artifacts, including the documented reproduced limitation.
