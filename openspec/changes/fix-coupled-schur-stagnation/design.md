# Design

## Context

See proposal.md. Instrumented Python execution against isolated core71598b0 and mode6b9b783 shows Schur::try_new(..., EPSILON, 10000) returns None at all three reported field failures and additional contour evaluations. Seventeen unique actual native matrices are preserved in delivery/2026-12-08/consumer-coupled-mode-reports/captured-generators.json. The normal roots are selected by flux already; replacing a presumed sign-of-kz rule would be unrelated.

## Goals / Non-Goals

Goals: recover valid directional seeds when the numerical QR iteration stagnates; preserve exact behavior when the initial solve converges promptly and the existing physical operator.

Non-goals: widen material eligibility, alter characteristic gauge, change polynomial/Bézout projectors or tolerances, perturb beta or constitutive tensors, truncate stacks, or silently reconstruct through Transfer4.

## Decisions

1. Use the original eigensolve with an initial64-iteration budget. On nonconvergence, retry a Schur decomposition of K+sI with s=i*max_ij|Kij|, then subtract s from each root. This is the exact identity spec(K+sI)=spec(K)+s, not added absorption or a changed spectral point. Retain typed failure on nonfinite/zero/overflowed scales, nonconvergence or invalid results. Avoid zeroing small root imaginary parts.
2. Use existing scalar precision and algebra; no conversion of generic complex matrices to f64. Keep directional flux and all factor-product, Sylvester, Bézout, rank, invariance and projector checks. Verify a scaled characteristic residual on fallback roots before using them, including the discarded terms through the existing full factor-product check; do not infer eigenvalue forward accuracy from that residual alone.
3. User-approved policy update: an initial64-iteration solve, checked translated retry, and original10000-iteration solve only if the retry is unusable. Solves converging within64 iterations retain exact results; those formerly requiring longer may change rounding, subject to unchanged physical tolerances and projector safeguards. This is not a global fast-math policy or tolerance relaxation. Real Schur and scalar rescaling both failed some adjacent diagnostic samples.
4. Independent replay evidence: 17/17 failed captured matrices converge after the scalar translation. Maximum eigenvalue mismatch versus NumPy/LAPACK, scaled by the original generator infinity norm and matched over permutations, is3.562829005212057e-15. Scaled determinant residuals are small; neither replaces physical field validation. Preserve raw replay logs and source.
5. Acceptance targets fixed now: fallback eigenvalues within1e-11 generator-scaled of independently refined references on conditioned captured fixtures; existing projector criteria unchanged; all12 supplied rotated dielectric modes recover with both field APIs; tangential interface residual <=1e-7 relative to physical component reference scales; gauge-aligned fields <=1e-6 against independently integrated constant-layer Maxwell solutions or conditioned Transfer4 plus independent interface checks. Near-zero components use an independently specified reference-scaled absolute floor. Explicitly report unresolved cutoff/conditioning cases rather than relaxing tolerances.

## Risks / Trade-offs

- Subtracting the numerical shift introduces cancellation -> qualify original-matrix residuals, root forward errors, both directional groups and downstream projector checks, including small roots and unsupported conditioning controls.
- Generic f32 or optional precision pathways differ -> qualify the existing supported compiler/scalar matrix, preserving typed failure where precision is inadequate.
- A long solve remains possible if translated recovery fails -> report measured cost and no production speed guarantee.

## Migration Plan

Isolated core branch and focused PR after experiment evidence. Preserve unchanged-path bit regressions and complete scientific tests. Qualify mode fields using the exact candidate core dependency; package/publish core and update mode dependency only through existing review/release gates. Original dirty development repositories remain untouched. No merge/publication under this planning change alone.

## Approved early-retry evidence

The first10000-iteration-before-retry candidate passed physical checks but produced4–7s rotated dielectric searches and an existing hybrid sweep exceeded several minutes. Its incomplete Python run was interrupted after59 passes and must not be reported as a full pass. The user explicitly approved the64/translation/10000 policy after a separate experiment reproduced all12 independent rotated dielectric field checks, reduced tested searches to roughly0.06–0.1s and passed both hybrid sweeps in6s. Full relevant suites and exact-head qualification remain required; the earlier unconditional unchanged-path bit promise is limited as stated above.
