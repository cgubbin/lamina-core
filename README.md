# lamina-core

Planar electromagnetic response for computational photonics.

[User guide](https://cgubbin.github.io/lamina-mode/packages/core/) · [Examples](https://cgubbin.github.io/lamina-mode/showcase/) · [Rust API](https://docs.rs/lamina-core/0.2.5/lamina_core/)

Calculate thin-film reflection, transmission and absorption using specialised transfer and scattering formulations, with physical derivatives and coupled tensor support.

Add `lamina-core = "=0.2.5"`, `ndarray = "0.17.2"` and `num-complex = "0.4.6"` to your Cargo dependencies. Rust 1.85 or newer is required.

```rust
use lamina_core::{
    CoordinateInput, Coordinates, InPlaneCoordinate, IncidentSide, MaterialStack,
    Polarisation, RealAxisEvaluator, Scatter2, SpectralCoordinate, Stack,
    material::Constant,
    units::{InverseLengthUnit, Length, LengthUnit},
};
use ndarray::arr0;
use num_complex::Complex64;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let air = Constant::new(1.0, 1.0);
    let film = Constant::new(2.25, 1.0); // relative epsilon = 2.25; index = 1.5
    let stack: MaterialStack<Complex64> = Stack::from_materials(air, air)
        .material_layer(film, Length::nanometres(500.0f64))
        .finalise();
    let system = Coordinates::new(
        SpectralCoordinate::VacuumWavelength(LengthUnit::Nanometre),
        InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
    );
    let input = CoordinateInput::intrinsic(system, arr0(1550.0), arr0(0.0))?;
    let response = RealAxisEvaluator::new(Scatter2::new())
        .evaluate(input, &stack, Polarisation::TransverseElectric)?;
    let power = response.power(IncidentSide::Left)?;
    let (r, t, a) = (power.reflectance()[()], power.transmittance()[()],
                     power.absorptance()[()]);
    assert!((r + t + a - 1.0).abs() < 1e-12);
    assert!(a.abs() < 1e-12);
    println!("R = {r:.8}, T = {t:.8}, A = {a:.8}");
    Ok(())
}
```

Run with `cargo run`. For this 500 nm, index-1.5 film at 1550 nm, R is approximately 0.00177376 and T is 0.99822624. The material constructor takes relative permittivity and permeability.

## Analytic tangential source response

The retained complex-plane state for Transfer4 and Scatter4 provides
`coupled_source_jump_response(source, observer, jump)`. It returns the field
`t = (Ex, Z0 Hy, Ey, -Z0 Hx)` for the prescribed jump
`t(z_source+) - t(z_source-) = jump`, on the caller's retained analytic sheet.
Source and observation points must be distinct and strictly inside finite layers.
Depths use centimetres; canonical angular wave numbers use inverse centimetres.
All jump and response components share the caller's field units.

Run `cargo run --example coupled_source_jump` for a complete example. This
value-only operation uses the same outgoing analytic bases as the coupled pole
residue, without requiring a modal count or derivative seed. The owned result
includes the source, observer, spectral coordinates and source matching margin
`σ_min / σ_max`. An unresolved margin (at most `64 * f64::EPSILON`) or unusable
analytic basis returns a typed numerical error.

This operation supplies a tangential state response. Physical electric-current
coupling, longitudinal contact terms and SI Green-tensor prefactors belong to
the physical Green formulation. It adds no coincident or interface trace,
spectral derivatives, adaptive basis selection or automatic branch changes.
Analytic propagation can lose directional rank in thick evanescent structures
before the driven Scatter4 path fails. A numerical refusal does not identify a
physical pole or establish its multiplicity.

## Directional numerical support

The coupled scattering backend selects directional invariant subspaces using
propagation roots and flux. If the initial Schur iteration does not converge,
it retries an algebraically equivalent scalar-translated generator and undoes
the translation in its roots. This does not add material absorption or move
the physical spectral coordinate. Recovered roots must satisfy the original
matrix residual and the existing factorisation and projector diagnostics.
Unresolved numerical conditioning still returns an error; a directional
selection failure alone does not establish physical defectivity.

## License

MIT OR Apache-2.0; see the repository license files.

## Floating-point environment

Ordinary Rust callers must use Rust's default IEEE floating-point environment: round-to-nearest, masked exceptions and gradual underflow. In particular, do not execute ordinary Rust numerical code with denormals-are-zero enabled. A foreign interface must establish the default environment before entering Rust, then restore its caller's controls after returning. Controls belong to each executing thread; configuring one thread does not configure an unrelated worker pool. Python consumers should use the protected public package interfaces.

## Scalar state-ratio propagation

`propagate_scalar_ratio` transports the local scalar Maxwell state ratio
`y = u' / (f u)` through a homogeneous region, with `f = mu` for TE electric
fields or `f = epsilon` for TM magnetic fields. Supply the squared longitudinal
angular wavenumber in cm^-2, signed distance in cm and dimensionless material
factor. Interface continuity is expressed in `y`; electric and magnetic state
choices must use their corresponding factor.

The operation accepts scalar values or supported jets. Oscillatory propagation
uses the same entire-function state kernel as Transfer2. In an evanescent region
it retains the exponentially small correction separately from the limiting
ratio, preserving small complex components that a rounded hyperbolic tangent
can erase. The returned denominator diagnostic is a conditioning indicator,
not an error bound or a modal normalisation.

Field nodes are poles of this ratio chart. A singular/unresolved denominator,
nonfinite result or attenuation below the normal floating-point range returns a
`ScalarRatioError`; no alternate matching plane or branch is selected silently.
This is a local continuous operation, not a modal discovery algorithm. Ordinary
Rust callers must follow the floating-point environment contract above.
