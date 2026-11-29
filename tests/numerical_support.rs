use lamina_core::{
    CanonicalCoordinates, Channel, ComplexPlaneEvaluator, Constant, ConstitutiveError,
    DeterminantEvaluationError, ExteriorBranch, ExteriorWavevectors, FiniteLayerIndex, ModeJet1,
    ScalarAlgebra, Scatter4, Scatter4Error, Stack, StackRegion, Transfer4, Transfer4Error,
    units::Length,
};
use ndarray::{Ix0, arr0};
use num_complex::Complex64 as C;
type J = ModeJet1<C, Ix0>;

fn coordinates(k0: f64, beta: f64) -> CanonicalCoordinates<J> {
    CanonicalCoordinates::new(
        J::lift_constant(arr0(k0.into())),
        J::lift_constant(arr0(beta.into())),
    )
}
fn exteriors(k0: f64, beta: f64) -> ExteriorWavevectors<J> {
    let wave = J::lift_constant(arr0((C::from(k0 * k0 - beta * beta)).sqrt()));
    let pair = ExteriorBranch::Pair([wave.clone(), wave]);
    ExteriorWavevectors::from_branches(Some(pair.clone()), Some(pair))
}

#[test]
fn isotropic_longitudinal_zero_names_the_layer_in_both_coupled_backends() {
    for (epsilon, mu) in [(0.0, 1.0), (1.0, 0.0)] {
        let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
            .analytical_layer(
                Constant::magnetodielectric(epsilon, mu),
                Length::centimetres(0.3),
            )
            .finalise();
        let region = StackRegion::Layer(FiniteLayerIndex::new(0));
        macro_rules! check {
            ($backend:expr, $error:ident) => {
                let solver = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, $backend).unwrap();
                assert!(matches!(
                    solver.checked_determinant(
                        &coordinates(2.0, 0.3), &exteriors(2.0, 0.3), Channel::Coupled
                    ),
                    Err(DeterminantEvaluationError::Backend {
                        source: $error::Constitutive(
                            ConstitutiveError::NormalComponentVanishes { region: actual }
                        )
                    }) if actual == region
                ));
            };
        }
        check!(Transfer4::new(), Transfer4Error);
        check!(Scatter4::new(), Scatter4Error);
    }
}

#[test]
fn zero_vacuum_wavenumber_names_the_coupled_coordinate_failure() {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.0), Length::centimetres(0.3))
        .finalise();
    macro_rules! check {
        ($backend:expr, $error:ident) => {
            let solver = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, $backend).unwrap();
            assert!(matches!(
                solver.checked_determinant(
                    &coordinates(0.0, 0.3),
                    &exteriors(0.0, 0.3),
                    Channel::Coupled
                ),
                Err(DeterminantEvaluationError::Backend {
                    source: $error::ZeroVacuumWavenumber
                })
            ));
        };
    }
    check!(Transfer4::new(), Transfer4Error);
    check!(Scatter4::new(), Scatter4Error);
    check!(
        Scatter4::continued_from(2.0.into(), 0.3.into()),
        Scatter4Error
    );
}

#[test]
fn near_zero_coordinates_record_each_backend_outcome() {
    let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
        .analytical_layer(Constant::dielectric(4.0), Length::centimetres(0.3))
        .finalise();
    let transfer = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, Transfer4::new()).unwrap();
    let scatter = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, Scatter4::new()).unwrap();
    for k0 in [1.0, 1e-4, 1e-8, 1e-12, 1e-20, 1e-40, 1e-80] {
        let beta = 0.4 * k0;
        let t = transfer
            .checked_determinant(
                &coordinates(k0, beta),
                &exteriors(k0, beta),
                Channel::Coupled,
            )
            .map(|d| d.value().value()[()]);
        let s = scatter
            .checked_determinant(
                &coordinates(k0, beta),
                &exteriors(k0, beta),
                Channel::Coupled,
            )
            .map(|d| d.value().value()[()]);
        eprintln!("k0={k0:e} beta={beta:e} transfer={t:?} scatter={s:?}");
        if k0 >= 1e-8 {
            assert!(t.is_ok() && s.is_ok());
        }
    }
    for beta in [0.0, 1e-12, 1e-8, 1e-4] {
        assert!(
            transfer
                .checked_determinant(
                    &coordinates(1.0, beta),
                    &exteriors(1.0, beta),
                    Channel::Coupled
                )
                .is_ok()
        );
        assert!(
            scatter
                .checked_determinant(
                    &coordinates(1.0, beta),
                    &exteriors(1.0, beta),
                    Channel::Coupled
                )
                .is_ok()
        );
    }
}

#[test]
fn longitudinal_entry_sweep_has_an_explicit_zero_boundary() {
    for epsilon in [-1e-8, -1e-12, 0.0, 1e-12, 1e-8, 1.0] {
        let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
            .analytical_layer(Constant::dielectric(epsilon), Length::centimetres(0.3))
            .finalise();
        let solver = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, Transfer4::new()).unwrap();
        let result = solver.checked_determinant(
            &coordinates(2.0, 0.3),
            &exteriors(2.0, 0.3),
            Channel::Coupled,
        );
        eprintln!(
            "epsilon={epsilon:e} transfer={:?}",
            result.as_ref().map(|d| d.value().value()[()])
        );
        if epsilon == 0.0 {
            assert!(matches!(
                result,
                Err(DeterminantEvaluationError::Backend {
                    source: Transfer4Error::Constitutive(
                        ConstitutiveError::NormalComponentVanishes { .. }
                    )
                })
            ));
        }
    }
}
