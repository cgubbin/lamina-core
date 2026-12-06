# Coupled left-null correction: numerical qualification

## Reproduced defect and source

Published core0.2.4:27b2e283a6a78360dbc0f8f3119587875a8db7c1, archive
c965f8480791435e2ee7a79c56f6698f8b54134233fa36f78b7b089bb074ee07.
No Green patch is used. The preserved public API-only reproducer uses registry
core0.2.4, ndarray and num-complex; no mode or Green numerical implementation.

Vacuum/epsilon4-mu1/vacuum slab; fixed k0SI=2400000/m,
betaSI=3908154.005915595/m, source3.9e-7m, observation1.7e-7m.
The width `nextafter(6e-7,+infinity)` is6.000000000000001e-7m.
The selected root is held at its independently solved analytic value; no
geometry perturbation is used as a production workaround.

Before correction:
- advertised sigma_min/sigma_max2.1534467588059977e-16;
- actual left matching residual ||wN||/(||w|| ||N||F)=0.036903785485686194;
- independent outgoing scalar-Maxwell left-null residual0.10308061094194668;
- physical betaSI electric residue yy0.1899627947611714, versus independent
  analytic/contour value0.18565857774737 (about2.3% error).
- adjacent ULP widths produce the correct residue. The complete red regression
  fails on the released numerical routine, not merely an unexecuted hypothesis.

A small singular value/reconstruction defect does not alone qualify a null row.
The near-zero U column was inaccurate; the corrected operation uses right-only
SVDs of N and N-adjoint and independently checks both actual null residuals.
The scalar boundary equation provides a reference outside the SVD/matching
normalisation implementation.

## Corrected scientific evidence

Three adjacent width representations, both centimeter-scale and optical-scale
slabs, both observers and Transfer4/Scatter4 pass. Actual matching and independent
outgoing-null residuals are about1e-16–5e-16, including the failing ULP case.
Independent scalar Wronskian electric yy residues are checked at1e-8 absolute;
no source sign, canonical/SI conversion or denominator formula changes.

All16 tangential source-jump residue entries are compared against independently
solved off-pole response contours on the failing case: radii20/10 canonical
cm^-1,16/32 nodes, both observers and both backends. Maximum scaled matrix
mismatch1.285e-13. Shrinking-offset source responses recover the residue within
4.62e-7, meeting the unchanged1e-6 budget. No tolerance widening, artificial loss
or rounded-centre exception is introduced. Synthetic inaccurate left and right
directions are refused even for a matrix whose smallest singular value is zero.

Existing spectral order/seed, nullity, double-zero/transversality, dispersive
anisotropic residues/rates and scalar/direct regressions pass unchanged.
The public relative_boundary_defect retains its singular-value-ratio meaning;
actual vector-residual eligibility is an additional check. Failed directions
use existing NoNullVector, with no new public variants or signatures.

## Engineering and performance

Local full source:1635 tests passed,2 unchanged ignores. Strict all-target/
all-feature Clippy, formatting and rustdoc pass. Complete compiler/archive and
review-PR evidence are pending final qualification.

Existing manual single-process test profile sample, same fixture/runner:

| Operation | Before ns/call | After ns/call |
|---|---:|---:|
| Mode recovery | 361198 | 369576 |
| Six field components | 564244 | 560056 |
| Source-jump residue | 1686561 | 1632856 |

These small variations do not establish a speedup. Two right-only4x4 SVDs replace
one U/V decomposition; the extra measured checks are confined to the explicitly
requested residue operation. Direct source responses, driven calculations,
characteristics and ordinary field reconstruction are unchanged.

## Limits and review gate

Analytic propagation/rank restrictions and supported simple-pole envelope remain
unchanged. This correction does not prove arbitrary nonnormal/defective regimes
or field-space completeness. No global modal sum, new source/contact convention,
new core API or speculative generalisation is included.

The previous source-response reference documentation incorrectly called core's
exponential Pade. Actual core code uses fixed-degree16 scaled Taylor/Horner;
independent references use separately assembled Maxwell equations, adaptive
Taylor/direct summation and pivoted LU, plus independent scalar Wronskians.
Only the inaccurate comment/documentation is corrected; no propagator changes.

Submit the focused correction for review before a subsequent patch release.
Green's physical C05 candidate remains registry-pinned0.2.4, unpublished and not
accepted until the correction is delivered and end-to-end qualification passes.
The published alpha3 direct/radiation integration baseline is unaffected by this
pole-routine correction and remains preserved.
