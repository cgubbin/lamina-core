//! A05 independent Maxwell/Fresnel references. No production implementation.
#![allow(clippy::excessive_precision)] // Preserve independently exported f64 data.
use crate::{
    Backend, CanonicalCoordinates, Channel, ComplexPlane, ComplexPlaneEvaluator, ConstitutiveError,
    ConstitutiveTensor, ExteriorBranch, ExteriorWavevectors, FiniteLayerIndex, IncidentSide,
    PlaneWaveAmplitudes, Polarisation, ProjectJonesAmplitudes, Rotation, ScalarAlgebra, Scatter2,
    Scatter4, StackRegion, TensorConstitutiveLift, Transfer2, Transfer4,
    backend::{CoupledWorkspace, PlaneWaveSolutionSource},
    input::{CanonicalStack, canonical::CanonicalLayer},
    test_support::jet::HoloJ1 as J,
};
use nalgebra::DMatrix;
use ndarray::arr0;
use num_complex::Complex64 as C;

struct ConformanceReference {
    loss: f64,
    beta: f64,
    s: [[C; 4]; 4],
    fields: [[C; 4]; 6],
    absorptance: [f64; 4],
}
struct DerivativeReference {
    name: &'static str,
    s: [[C; 4]; 4],
    fields: [[C; 4]; 6],
}
include!("conformance_reference.rs");

fn seed(value: C, rate: f64) -> J {
    J::from_parts(arr0(value), arr0(C::from(rate)))
}
fn constant(value: f64) -> J {
    seed(C::from(value), 0.)
}
#[derive(Clone)]
struct Material {
    tensors: [ConstitutiveTensor<J>; 2],
    separable: bool,
}
impl TensorConstitutiveLift<ComplexPlane, Material> for J {
    fn constitutive_tensors(
        _: StackRegion,
        material: &Material,
        _: &Self,
    ) -> Result<[ConstitutiveTensor<Self>; 2], ConstitutiveError> {
        Ok(material.tensors.clone())
    }
    fn is_separable(material: &Material) -> bool {
        material.separable
    }
}
fn isotropic(epsilon: C) -> Material {
    Material {
        tensors: [
            ConstitutiveTensor::Isotropic(seed(epsilon, 0.)),
            ConstitutiveTensor::Isotropic(constant(1.)),
        ],
        separable: true,
    }
}
fn rotation() -> Rotation<f64> {
    let (sx, cx) = 0.45_f64.sin_cos();
    let (sz, cz) = 0.3_f64.sin_cos();
    Rotation::from_matrix([
        [cz, -sz * cx, sz * sx],
        [sz, cz * cx, -cz * sx],
        [0., sx, cx],
    ])
    .unwrap()
}
fn rotated(values: [C; 3]) -> [[C; 3]; 3] {
    rotation().rotate(&std::array::from_fn(|r| {
        std::array::from_fn(|c| if r == c { values[r] } else { C::from(0.) })
    }))
}
fn coupled<B>(backend: B, loss: f64, beta_value: f64, direction: &str) -> CoupledWorkspace<J>
where
    B: Backend<J, ComplexPlane, Workspace = CoupledWorkspace<J>>,
{
    let epsilon = rotated([
        C::new(4., 0.2 * loss),
        C::new(5., 0.3 * loss),
        C::new(6., 0.4 * loss),
    ]);
    let mu = rotated([
        C::new(1.1, 0.01 * loss),
        C::new(0.9, 0.02 * loss),
        C::new(1.2, 0.03 * loss),
    ]);
    let rate = rotated([C::from(0.), C::from(1.), C::from(0.)]);
    let material = Material {
        tensors: [
            ConstitutiveTensor::Full(std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    J::from_parts(
                        arr0(epsilon[r][c]),
                        arr0(if direction == "principal" {
                            rate[r][c]
                        } else {
                            C::from(0.)
                        }),
                    )
                })
            })),
            ConstitutiveTensor::Full(mu.map(|row| row.map(|v| seed(v, 0.)))),
        ],
        separable: false,
    };
    let stack = CanonicalStack::new(
        isotropic(C::from(1.)),
        isotropic(C::from(2.25)),
        vec![CanonicalLayer::new(
            material,
            seed(C::from(0.6), f64::from(direction == "width")),
        )],
    );
    let k = seed(C::from(2.7), f64::from(direction == "k"));
    let beta = seed(C::from(beta_value), f64::from(direction == "beta"));
    let branch = |epsilon| {
        let q = k
            .square()
            .scale(C::from(epsilon))
            .subtract(&beta.square())
            .sqrt();
        ExteriorBranch::Pair([q.clone(), q])
    };
    let exterior = ExteriorWavevectors::from_branches(Some(branch(1.)), Some(branch(2.25)));
    let evaluator = ComplexPlaneEvaluator::<J, _, _>::from_canonical_stack(stack, backend);
    evaluator
        .retain(
            CanonicalCoordinates::new(k, beta),
            exterior,
            Channel::Coupled,
        )
        .unwrap()
        .workspace()
        .clone()
}
fn matrix(workspace: &CoupledWorkspace<J>, derivative: bool) -> DMatrix<C> {
    let solution = workspace.solution();
    DMatrix::from_fn(4, 4, |r, c| {
        let side = if c < 2 {
            IncidentSide::Left
        } else {
            IncidentSide::Right
        };
        let jones = solution
            .entries()
            .project_jones_amplitudes(solution.context(), side);
        let same = (r < 2) == (c < 2);
        let v = if same {
            jones.reflection(r % 2, c % 2)
        } else {
            jones.transmission(r % 2, c % 2)
        }
        .unwrap();
        if derivative {
            v.first()[()]
        } else {
            v.value()[()]
        }
    })
}
fn fields(workspace: &CoupledWorkspace<J>, depth: f64, derivative: bool) -> DMatrix<C> {
    DMatrix::from_fn(6, 4, |r, c| {
        let side = if c < 2 {
            IncidentSide::Left
        } else {
            IncidentSide::Right
        };
        let fields = workspace
            .fields(
                side,
                c % 2,
                StackRegion::Layer(FiniteLayerIndex::new(0)),
                &constant(depth),
            )
            .unwrap();
        let entry = &fields[r / 3][r % 3];
        // Projector * reference has incoming primary field 1/2 here.
        2. * if derivative {
            entry.first()[()]
        } else {
            entry.value()[()]
        }
    })
}
fn port_weights(beta: f64) -> [f64; 4] {
    let ql = (2.7_f64.powi(2) - beta * beta).sqrt();
    let qr = (2.25 * 2.7_f64.powi(2) - beta * beta).sqrt();
    [ql / 5.4, ql / 5.4, qr / 5.4, qr / (5.4 * 2.25)]
}
fn flux_normalised(s: &DMatrix<C>, beta: f64) -> DMatrix<C> {
    let g = port_weights(beta);
    DMatrix::from_fn(4, 4, |r, c| s[(r, c)] * (g[r] / g[c]).sqrt())
}
#[test]
fn rotated_electric_and_magnetic_tensors_match_independent_driven_maxwell() {
    for reference in &REFERENCE {
        for (name, workspace) in [
            (
                "Transfer4",
                coupled(Transfer4::new(), reference.loss, reference.beta, ""),
            ),
            (
                "Scatter4",
                coupled(Scatter4::new(), reference.loss, reference.beta, ""),
            ),
        ] {
            let s = matrix(&workspace, false);
            let expected = DMatrix::from_fn(4, 4, |r, c| reference.s[r][c]);
            let error = (&s - &expected).norm();
            assert!(
                error < 2e-9,
                "{name} loss={} beta={} S error={error:e}",
                reference.loss,
                reference.beta
            );
            let actual_fields = fields(&workspace, 0.17, false);
            let expected_fields = DMatrix::from_fn(6, 4, |r, c| reference.fields[r][c]);
            let field_error = (&actual_fields - &expected_fields).norm();
            assert!(field_error < 2e-9, "{name} fields error={field_error:e}");
            let normalised = flux_normalised(&s, reference.beta);
            for c in 0..4 {
                let absorbed = 1. - normalised.column(c).norm_squared();
                assert!((absorbed - reference.absorptance[c]).abs() < 2e-9);
                assert!(absorbed >= -2e-9);
            }
            if reference.loss == 0. {
                assert!(
                    (normalised.adjoint() * &normalised - DMatrix::<C>::identity(4, 4)).norm()
                        < 2e-9
                );
            }
            // Interface continuity is independent of volume ODE residuals.
            for (depth, region) in [
                (0., StackRegion::LeftExterior),
                (0.6, StackRegion::RightExterior),
            ] {
                for (side, wave) in [
                    (IncidentSide::Left, 0),
                    (IncidentSide::Left, 1),
                    (IncidentSide::Right, 0),
                    (IncidentSide::Right, 1),
                ] {
                    let inside = workspace
                        .fields(
                            side,
                            wave,
                            StackRegion::Layer(FiniteLayerIndex::new(0)),
                            &constant(depth),
                        )
                        .unwrap();
                    let outside = workspace.fields(side, wave, region, &constant(0.)).unwrap();
                    for (component, index) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        assert!(
                            (inside[component][index].value()[()]
                                - outside[component][index].value()[()])
                                .norm()
                                < 2e-9
                        );
                    }
                }
            }
            eprintln!(
                "{name} loss={} beta={} S error={error:e} field error={field_error:e}",
                reference.loss, reference.beta
            );
        }
    }
}
#[test]
fn reciprocity_uses_opposite_beta_and_declared_port_phase() {
    let parity = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![
        C::from(1.),
        C::from(-1.),
        C::from(1.),
        C::from(-1.),
    ]));
    for (plus, minus) in [
        (
            coupled(Transfer4::new(), 0., 0.7, ""),
            coupled(Transfer4::new(), 0., -0.7, ""),
        ),
        (
            coupled(Scatter4::new(), 0., 0.7, ""),
            coupled(Scatter4::new(), 0., -0.7, ""),
        ),
    ] {
        let p = flux_normalised(&matrix(&plus, false), 0.7);
        let m = flux_normalised(&matrix(&minus, false), -0.7);
        assert!((&p - &parity * m.transpose() * &parity).norm() < 2e-9);
        assert!((&p - m.transpose()).norm() > 1e-3); // Wrong port phase is detected.
        assert!((&p - &parity * p.transpose() * &parity).norm() > 1e-3); // Wrong beta is detected.
    }
}
#[test]
fn physical_interface_material_and_coordinate_rates_match_independent_sweeps() {
    for reference in &DERIVATIVES {
        for workspace in [
            coupled(Transfer4::new(), 0., 0.7, reference.name),
            coupled(Scatter4::new(), 0., 0.7, reference.name),
        ] {
            let expected = DMatrix::from_fn(4, 4, |r, c| reference.s[r][c]);
            let expected_fields = DMatrix::from_fn(6, 4, |r, c| reference.fields[r][c]);
            let s_error = (matrix(&workspace, true) - &expected).norm() / expected.norm().max(1.);
            let field_error = (fields(&workspace, 0.17, true) - &expected_fields).norm()
                / expected_fields.norm().max(1.);
            assert!(s_error < 3e-7, "{} S rate {s_error:e}", reference.name);
            assert!(
                field_error < 3e-7,
                "{} field rate {field_error:e}",
                reference.name
            );
            eprintln!(
                "direction={} S rate error={s_error:e} field rate error={field_error:e}",
                reference.name
            );
        }
    }
}

fn scalar_stack(width: f64, loss: f64) -> CanonicalStack<Material, J> {
    CanonicalStack::new(
        isotropic(C::from(1.)),
        isotropic(C::from(2.25)),
        vec![CanonicalLayer::new(
            isotropic(C::new(4., loss)),
            constant(width),
        )],
    )
}
fn scalar_coordinates() -> (CanonicalCoordinates<J>, ExteriorWavevectors<J>) {
    let k = seed(C::from(2.7), 1.);
    let beta = constant(0.7);
    let branch = |epsilon| {
        k.square()
            .scale(C::from(epsilon))
            .subtract(&beta.square())
            .sqrt()
    };
    let exterior = ExteriorWavevectors::new(branch(1.), branch(2.25));
    (CanonicalCoordinates::new(k, beta), exterior)
}
fn assert_scalar(actual: &J, expected: C, expected_rate: Option<C>, label: &str) {
    assert!(
        (actual.value()[()] - expected).norm() < 2e-9,
        "{label} value {} expected {expected}",
        actual.value()[()]
    );
    if let Some(rate) = expected_rate {
        assert!(
            (actual.first()[()] - rate).norm() < 2e-8,
            "{label} rate {} expected {rate}",
            actual.first()[()]
        );
    }
}
#[test]
fn all_four_backends_reproduce_independent_fresnel_values_and_rates() {
    let (coordinates, exterior) = scalar_coordinates();
    for (index, polarisation) in [
        Polarisation::TransverseElectric,
        Polarisation::TransverseMagnetic,
    ]
    .into_iter()
    .enumerate()
    {
        macro_rules! scalar {
            ($backend:expr) => {{
                let evaluator = ComplexPlaneEvaluator::<J, _, _>::from_canonical_stack(
                    scalar_stack(0.6, 0.),
                    $backend,
                );
                let state = evaluator
                    .retain(coordinates.clone(), exterior.clone(), polarisation)
                    .unwrap();
                let solution = state.workspace().solution();
                let a: PlaneWaveAmplitudes<J> = solution.amplitudes(IncidentSide::Left);
                let (r, t) = a.into_parts();
                assert_scalar(
                    &r,
                    SCALAR[index][0],
                    Some(SCALAR_RATE[index][0]),
                    "scalar r",
                );
                assert_scalar(
                    &t,
                    SCALAR[index][1],
                    Some(SCALAR_RATE[index][1]),
                    "scalar t",
                );
            }};
        }
        scalar!(Transfer2::new());
        scalar!(Scatter2::new());
        macro_rules! coupled {
            ($backend:expr) => {{
                let evaluator = ComplexPlaneEvaluator::<J, _, _>::from_canonical_stack(
                    scalar_stack(0.6, 0.),
                    $backend,
                );
                let state = evaluator
                    .retain(
                        coordinates.clone(),
                        pair_exterior(&exterior),
                        Channel::Coupled,
                    )
                    .unwrap();
                let solution = state.workspace().solution();
                let a = solution
                    .entries()
                    .project_jones_amplitudes(solution.context(), IncidentSide::Left);
                assert_scalar(
                    a.reflection(index, index).unwrap(),
                    SCALAR[index][0],
                    Some(SCALAR_RATE[index][0]),
                    "coupled r",
                );
                assert_scalar(
                    a.transmission(index, index).unwrap(),
                    SCALAR[index][1],
                    Some(SCALAR_RATE[index][1]),
                    "coupled t",
                );
                assert!(a.reflection(index, 1 - index).unwrap().value()[()].norm() < 1e-12);
            }};
        }
        coupled!(Transfer4::new());
        coupled!(Scatter4::new());
    }
}
#[test]
fn scattering_preserves_the_independent_thick_absorbing_limit() {
    let (coordinates, exterior) = scalar_coordinates();
    for (width, expected) in &THICK {
        for (index, polarisation) in [
            Polarisation::TransverseElectric,
            Polarisation::TransverseMagnetic,
        ]
        .into_iter()
        .enumerate()
        {
            let evaluator = ComplexPlaneEvaluator::<J, _, _>::from_canonical_stack(
                scalar_stack(*width, 0.4),
                Scatter2::new(),
            );
            let state = evaluator
                .retain(coordinates.clone(), exterior.clone(), polarisation)
                .unwrap();
            let a: PlaneWaveAmplitudes<J> =
                state.workspace().solution().amplitudes(IncidentSide::Left);
            let (r, t) = a.into_parts();
            assert_scalar(&r, expected[index][0], None, "thick Scatter2 r");
            assert_scalar(&t, expected[index][1], None, "thick Scatter2 t");
        }
        let evaluator = ComplexPlaneEvaluator::<J, _, _>::from_canonical_stack(
            scalar_stack(*width, 0.4),
            Scatter4::new(),
        );
        let state = evaluator
            .retain(
                coordinates.clone(),
                pair_exterior(&exterior),
                Channel::Coupled,
            )
            .unwrap();
        let solution = state.workspace().solution();
        let a = solution
            .entries()
            .project_jones_amplitudes(solution.context(), IncidentSide::Left);
        for (index, expected) in expected.iter().enumerate() {
            assert_scalar(
                a.reflection(index, index).unwrap(),
                expected[0],
                None,
                "thick Scatter4 r",
            );
            assert_scalar(
                a.transmission(index, index).unwrap(),
                expected[1],
                None,
                "thick Scatter4 t",
            );
        }
    }
}

fn pair_exterior(exterior: &ExteriorWavevectors<J>) -> ExteriorWavevectors<J> {
    let pair = |branch: &ExteriorBranch<J>| {
        let q = branch.scalar().unwrap().clone();
        ExteriorBranch::Pair([q.clone(), q])
    };
    ExteriorWavevectors::from_branches(exterior.left().map(pair), exterior.right().map(pair))
}

#[test]
fn wrong_outgoing_sheet_fails_the_passive_interface_control() {
    let (coordinates, exterior) = scalar_coordinates();
    let wrong = ExteriorWavevectors::new(
        exterior.left().unwrap().scalar().unwrap().clone(),
        exterior.right().unwrap().scalar().unwrap().negate(),
    );
    let stack = CanonicalStack::new(isotropic(C::from(1.)), isotropic(C::from(2.25)), vec![]);
    let evaluator = ComplexPlaneEvaluator::<J, _, _>::from_canonical_stack(stack, Scatter2::new());
    let state = evaluator
        .retain(coordinates, wrong, Polarisation::TransverseElectric)
        .unwrap();
    let amplitudes: PlaneWaveAmplitudes<J> =
        state.workspace().solution().amplitudes(IncidentSide::Left);
    let (r, _) = amplitudes.into_parts();
    assert!(r.value()[()].norm() > 4.);
    assert!(1. - r.value()[()].norm_sqr() < -1.);
    // The raw complex-plane calculation can be algebraically finite on the
    // wrong physical sheet. A finite result alone cannot certify passivity.
}
