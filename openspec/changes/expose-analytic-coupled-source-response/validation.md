# Analytic coupled source response: qualification

## Scope and reproducibility

Base core commit: `2f12f5fa2a6b52d1a5d4e2067d3c23ec7d5577aa` (published 0.2.3).
Implementation is isolated on `feat/analytic-coupled-source-response`; the original development checkout is preserved. This is a source-jump value interface, not the physical electric Green residue implementation. Green alpha3 remains unchanged.

Run `cargo test --locked source_jump_ -- --nocapture` and
`cargo run --locked --example coupled_source_jump`. Complete core and packaged
qualification results are recorded below when finished. No upstream
normalisation, projector, exterior or characteristic algorithm is replaced.

## Mathematical convention

State `t=(Ex,Z0 Hy,Ey,-Z0 Hx)`. With analytic outgoing bases L and R,
`N=[L(zs)|-R(zs)]`, solve `N a=-j` for the jump
`t(zs+)-t(zs-)=j`. Reconstruct using L below and R above the source.
No source conjugation is used. Coordinates are cm and angular cm^-1.
Jump and response entries use the same caller-chosen field units. The operation
has no SI electric-current map, longitudinal contact term or derivative result.

## Independent references and negative controls

- Homogeneous analytic directional projectors, both observers and backends.
- Cartesian Maxwell equations independently assembled from rotated permittivity
  and permeability tensors; scaled Taylor exponential and pivoted LU reference,
  distinct from core's generator construction and fixed-degree jet Taylor implementation.
- Separable TE zero components use an absolute `1e-12` control. Source-side
  shrinking traces recover the prescribed jump.
- Rotated full tensor, magnetic anisotropy, asymmetric dispersive exteriors,
  complex samples, split identical layers and reversed sampling order.
- Complex source superposition and independent block basis gauge changes.
- Wrong jump sign and extra source conjugation are required to disagree.
- Invalid/interface/coincident points, nonfinite input, absent retained workspace,
  synthetic directional rank loss, and singular/near-singular matching fail
  explicitly. Existing residue Count/seed and full retained residue tests remain.

Off-pole vector comparisons use scaled budgets at most `1e-8`; separate
zero-component tests avoid division by physically zero components.

## Simple-pole evidence

Accepted anisotropic dispersive fixture, frequency pole near
`2.2991976420870586 - 0.7051360302342766i cm^-1` at beta `0.7 cm^-1`.
The rounded stored centre alone initially produced a limiting-error floor:
frequency best about `9e-7`, beta about `1.06e-6`, then worsening as the offset
shrunk. This is not removed by widening the scientific acceptance budget.
Three local Newton corrections using the existing matching determinant/jet
refine the centre separately for each spectral variable, without changing
production root or residue code.

Refined frequency centre:
`2.299197642087179 - 0.705136030234227i cm^-1`.
At held original k0, refined beta:
`0.6999999999989713 + 1.4221070971983979e-12 i cm^-1`.

For offsets `(0.6+0.8i)*[1e-3,1e-4,1e-5,1e-6,3e-7,1e-7]`, final scaled
errors on the two observer sides were:

| Spectral variable | z=0.17 cm | z=0.47 cm |
|---|---:|---:|
| k0 at fixed beta | 2.59e-7 | 2.80e-7 |
| beta at fixed k0 | 1.10e-7 | 1.16e-7 |

Independent Cauchy trapezoid evaluation uses radii `0.02,0.01 cm^-1` and
`32,64` nodes, both Transfer4/Scatter4 and both observers. Maximum scaled
integral/residue mismatch: `5.43e-14`; minimum contour matching margin:
`2.53e-4`. This fixture's contour-plus-limit test took about `2.97 s` locally
(Rust1.96 optimised test profile), including repeated evaluator compilation.
This is reproducibility evidence, not a production throughput guarantee.

## Numerical limits

Retained caller analytic exterior roots/material continuation are authoritative;
there is no global causal-sheet inference. A matching margin at most `64 eps`
is refused. Existing analytic directional rank threshold is `1e-10`.
The margin depends on representation and is not a multiplicity or error bound.
Analytic propagation can fail before stable driven scattering in thick evanescent
stacks. Sources/observers must be distinct finite-layer interiors. No interface,
coincident trace, exterior point, physical current, contact, derivative or
unconditional thick-stack support is claimed. Pole order and seed eligibility
remain separate in the unchanged residue operation. No new physical validation
claim follows merely from passing the retained tests.

## Engineering gates

Local source qualification: **1633 passed, 2 existing ignored** (baseline:
1626 passed, same 2 ignored). Strict all-target/all-feature Clippy, formatting,
strict rustdoc, the executable public example and 18 release-tooling tests pass.
Strict rustdoc exposed two baseline broken links; only their link syntax was
corrected. Default unoptimised development-example calls took about 44 ms each
on this machine; the optimised test contour timing above is not comparable to
that development profile. Existing evaluation paths are not changed and the
new SVD/solve work runs only when this additive operation is requested.

The existing Rust1.85/stable conformance workflow now additionally runs the
existing archive checker, from an extraction outside the sibling source tree.
Remote compiler/source/archive qualification **passed** on Rust1.85 and stable
in run47671150713, numeric commit9264126. Release-tooling run47671150707 also
passed. Registry-only archive tests passed locally with1633 tests and2 existing
ignores, using a fresh extraction/target without sibling patches. The preserved
unpublished validation archive has SHA256
`8b2ccd4011361d1f79ea03e0a2ee4a0ffd39add4737f1809f1a81160337dd305`.
It is a qualification artifact, not the registry's already-published0.2.3.

Focused review: https://github.com/cgubbin/lamina-core/pull/41 .
All five implementation tasks are complete. Numerical PR #41 was merged remotely
as `ac59b430a6e584befd2eaa60dab9b84858794ecf` after qualification passed.
No package publication or Green dependency change is included.
The final follow-up only records qualification and task status; numerical
implementation and its passed qualification commit are9264126.
No publication or Green dependency change is authorised at this package's
review gate.
