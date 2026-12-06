//! A tangential state jump on a caller-selected analytic exterior sheet.
use lamina_core::{
    CanonicalCoordinates, Channel, ComplexPlaneEvaluator, Constant, CoupledPolePoint,
    ExteriorBranch, ExteriorWavevectors, FiniteLayerIndex, ModeJet1, ScalarAlgebra, Scatter4,
    Stack, units::Length,
};
use ndarray::{Ix0, arr0};
use num_complex::Complex64 as C;
type J = ModeJet1<C, Ix0>;
fn constant(value: C) -> J {
    J::lift_constant(arr0(value))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.0), Length::centimetres(0.6))
        .finalise();
    // Angular wave numbers in cm^-1, not cycles/cm. Continue these square
    // roots consistently within the intended analytic neighborhood.
    let k0 = constant(C::new(2.4, -0.12));
    let beta = constant(C::new(0.7, 0.03));
    let kz = k0.square().subtract(&beta.square()).sqrt();
    let pair = ExteriorBranch::Pair([kz.clone(), kz]);
    let exterior = ExteriorWavevectors::from_branches(Some(pair.clone()), Some(pair));
    let evaluator = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, Scatter4::new())?;
    let state = evaluator.retain(
        CanonicalCoordinates::new(k0, beta),
        exterior,
        Channel::Coupled,
    )?;
    let point = |depth_cm| CoupledPolePoint {
        layer: FiniteLayerIndex::new(0),
        depth_cm,
    };
    // t=(Ex,Z0 Hy,Ey,-Z0 Hx), t(z_s+)-t(z_s-)=jump. All entries have the
    // same caller-chosen field units. This is not an SI current-density API.
    let jump = [
        C::new(0.3, 0.7),
        C::new(-0.2, 0.4),
        C::new(0.9, -0.3),
        C::new(-0.1, -0.5),
    ];
    for depth in [0.17, 0.47] {
        let started = std::time::Instant::now();
        let response = state.coupled_source_jump_response(point(0.39), point(depth), jump)?;
        let elapsed = started.elapsed();
        println!(
            "z={depth} cm, state={:?}, matching margin={:e}, response_seconds={:e}",
            response.tangential_state,
            response.relative_matching_margin,
            elapsed.as_secs_f64()
        );
    }
    // Coincident/interface sources have no trace convention in this operation.
    assert!(
        state
            .coupled_source_jump_response(point(0.39), point(0.39), jump)
            .is_err()
    );
    Ok(())
}
