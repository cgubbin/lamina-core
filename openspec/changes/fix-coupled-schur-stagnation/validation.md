# Coupled Schur stagnation correction

Implementation candidate, not merged or released. Source base core71598b0/core0.2.6 and mode6b9b783/lamina-py0.4.0. User approved early retry after the initial long-budget candidate demonstrated an unacceptable search slowdown.

## Numerical change

Attempt the existing Schur algorithm for64 iterations. On nonconvergence, solve the algebraically identical translated generator K+i*s*I, s=max|Kij|, then subtract i*s. Validate recovered roots against the original scaled generator, including the spectral magnitude bound. Existing directional flux, polynomial factors, Sylvester conditioning and projector safeguards remain unchanged. If the translated retry is unusable, retain the original10000-iteration solve. No beta displacement, physical loss, clipping, tolerance relaxation or geometry truncation. Promptly converged results retain their original bits; cases requiring longer may change rounding.

## Evidence

- Final core source:1623 library tests pass,1 ignored; integration binaries also pass (see final-core-tests.log). Current local compiler; remote MSRV1.85 and clean package gates still required.
- Candidate bindings:426 existing Python tests pass in24.45s, using mode0.4.0 code with the candidate dependency. This is local candidate qualification, not a public-only release installation.
- All12 supplied lossless rotated dielectric modes at0.3/0.6um and30/60deg reconstruct through field_arrays and sample_fields, with exact equality between these APIs.
- Independent NumPy constant-layer Maxwell propagation and boundary null-space matching: maximum gauge-aligned full-vector field error about9.5e-15; directed tangential and normal constitutive continuity residuals below1.7e-14. No equality imposed on discontinuous normal electric fields.
- Additional Rust regression reconstructs the three originally failing fixed poles using both Scatter4 and conditioned Transfer4, without re-refining them.
- All17 captured QR failures recover with independently matched eigenvalues; tests include unchanged prompt-convergence bits, small roots, nonfinite and zero-scale controls. Eigenvalue agreement alone is not the physical validation.
- Both existing hybrid branch-continuation sweeps pass; no mode-tracking rule changed.

## Same-host timing

Five calls/case; one thread for NumPy/OpenBLAS. Intel Core Ultra9 285HX, concurrent development load. Timing scope is identical public API, not MPB.

| Stack | Published baseline search median | Candidate search median |
|---|---:|---:|
|0.3um rotated dielectric,30deg|196.9ms|64.2ms|
|0.6um rotated dielectric,60deg|160.6ms|79.1ms|

Eleven-point field-call medians:1.605ms baseline vs1.727ms candidate for the0.3um case. For0.6um, baseline1.642ms covers only successful modes while candidate1.799ms covers all modes; those aggregates have different accepted populations and must not be presented as matched speedups. Baseline failed ten field calls across five repeats; candidate failed none. Object construction is measured separately but is not compilation. Search includes physical stack compilation and count/refinement; field calls include power normalisation and sampling. The public API does not expose every internal cost independently, so no invented stage decomposition is reported.

## Limits and next gates

Default physical APIs and material eligibility remain unchanged. This does not close lossy coupled basis support or floating-point environment isolation. A fallback seed residual is not an eigenvalue forward-error bound; downstream conditioning checks remain essential. Long retries remain possible on unsupported numerical cases. No production-scale or MPB performance claim.

Next: exact-head source and packaged remote qualification, maintainer review, then core patch publication and a mode/bindings dependency release through existing gates. The separate floating-point contract now protects foreign/native boundaries and worker tasks while ordinary Rust callers retain Rust's IEEE-environment precondition, as approved by the user. Complete the remaining consumer work before resuming Green P05.
