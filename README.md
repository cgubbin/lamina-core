# lamina-core

Planar electromagnetic response for computational photonics.

[User guide](https://cgubbin.github.io/lamina-mode/packages/core/) · [Examples](https://cgubbin.github.io/lamina-mode/showcase/) · [Rust API](https://docs.rs/lamina-core/0.2.2/lamina_core/)

Calculate thin-film reflection, transmission and absorption using specialised transfer and scattering formulations, with physical derivatives and coupled tensor support.

Add `lamina-core = "=0.2.2"`, `ndarray = "0.17.2"` and `num-complex = "0.4.6"` to your Cargo dependencies. Rust 1.85 or newer is required.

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

## License

MIT OR Apache-2.0; see the repository license files.
