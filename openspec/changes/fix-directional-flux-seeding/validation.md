# Validation evidence

Base: core main `16480c4d85f204ae3ec14f3a09ceea25bef99c85`.
Toolchain: Rust 1.96.0. Existing Cargo.lock and package versions are unchanged.

## Reproduction and independent reference

`tests/directional_flux.rs` reproduces `DefectiveLayer(0)` on the unpatched
source for a 0.1 um homogeneous vacuum layer at normal incidence, wavelength
1.55 um. Analytic reflection is zero and transmission is exp(i kappa d).
Transfer4 agrees with this independent result. The patched Scatter4 does too.
The same test covers epsilon=mu=4 and epsilon=2.25, mu=1.

The internal regression covers two- and four-component vacuum generators at
scales 1e-6, 1 and 4e4. It explicitly shows that the old all-ones inverse-iteration
seed returns positive flux near the negative root, whereas the revised routine
returns the correct sign and a balanced directional split. Repeated roots inside
the two separated directional groups remain eligible.

## Checks

```sh
cargo test --all-targets --locked --offline
cargo test --doc --locked --offline
cargo clippy --all-targets --locked --offline -- -D warnings
cargo fmt --check
```

- All-target core suite: 1,626 passed, 2 ignored (one is the manual timing test).
- Doctests: 3 passed, 2 ignored.
- Strict all-target Clippy and formatting pass.
- Isolated downstream Green consumer: 15 passed, including 324 four-backend
  six-field reductions and 48 comparisons against an independent Cartesian
  homogeneous full-tensor Fourier-resolvent reference. The latter checks each
  analytic residue using an independent 512-point contour integral; maximum
  contour discrepancy is 1.69e-14. Rotated-layer covariance, interface continuity,
  reciprocity and both Maxwell curl equations also pass.

The downstream build patches both core and units to a consistent isolated source
tuple; the registry 0.2.2 tuple remains preserved and still reproduces the defect.
This PR does not claim that a fixed package has been published.

## Representative cost

The ignored test can be run explicitly:

```sh
cargo test --test directional_flux directional_flux_driven_workload_timing -- --ignored --nocapture
```

It measures five repetitions of 1,000 eligible oblique Scatter4 driven evaluations
in a homogeneous epsilon=2.25, mu=1 layer. This problem succeeds with both source
versions; it does not compare the fixed response with a failed old solve.
Test profile opt-level=1, Intel Core Ultra 9 285HX, compilation excluded:

| Source | Repetitions, seconds per 1,000 | Median |
|---|---|---|
| Base | 0.146817, 0.103576, 0.102351, 0.102386, 0.101812 | 0.102386 |
| Fixed | 0.147431, 0.105560, 0.105711, 0.106313, 0.105384 | 0.105711 |

Measured median increase: 3.25%. This is a single-host diagnostic, not a universal
performance bound. More right-hand sides are offset partly by reusing one LU.

## Scope and limitations

The shift, real-root tolerance, flux metric, polynomial/Bézout construction and
scattering elimination are unchanged. This fixes a demonstrated seed-overlap
defect; it is not a proof of arbitrary nonnormal/subspace classification accuracy,
nor a relaxation of existing cutoff, separation or conditioning refusals.
No public API, version, tag or release policy changes are included.
