//! Coupled residue evidence against a separately integrated Maxwell Green
//! operator. This fixture does not define a public normalisation API.
#![allow(clippy::excessive_precision)] // Preserve independently exported f64 references.
use super::{exponential::exponential, matrix::sample_matrices};
use crate::{
    AnalyticalMaterialHandle, CanonicalCoordinates, Channel, ComplexPlaneEvaluator, ExteriorBranch,
    ExteriorWavevectors, FiniteLayerIndex, Rotation, ScalarAlgebra, Scatter4, SeedJet, Stack,
    StackRegion, Transfer4,
    test_support::{
        jet::HoloJ1,
        materials::{LinearDispersion, principal_region},
    },
};
use lamina_units::Length;
use nalgebra::DMatrix;
use ndarray::arr0;
use num_complex::Complex64 as C;

fn jet(value: C) -> HoloJ1 {
    <HoloJ1 as SeedJet>::constant(arr0(value))
}

#[test]
fn coupled_retained_pole_predicts_the_independent_source_jump_residue() {
    // Rz(0.3) Rx(0.45), constructed independently of Euler conventions.
    let (sx, cx) = 0.45_f64.sin_cos();
    let (sz, cz) = 0.3_f64.sin_cos();
    let rotation = Rotation::from_matrix([
        [cz, -sz * cx, sz * sx],
        [sz, cz * cx, -cz * sx],
        [0.0, sx, cx],
    ])
    .unwrap();
    let constant = |e| LinearDispersion::new(e, 0.0, 1.0, 0.0);
    let core = principal_region([constant(4.0), constant(5.0), constant(6.0)], rotation);
    let stack = Stack::builder(
        AnalyticalMaterialHandle::new(LinearDispersion::new(1.0, 0.03, 1.0, 0.0)).into(),
        AnalyticalMaterialHandle::new(LinearDispersion::new(1.0, 0.05, 1.0, 0.0)).into(),
    )
    .layer(core.clone(), Length::centimetres(0.6))
    .finalise();
    let split_stack = Stack::builder(
        AnalyticalMaterialHandle::new(LinearDispersion::new(1.0, 0.03, 1.0, 0.0)).into(),
        AnalyticalMaterialHandle::new(LinearDispersion::new(1.0, 0.05, 1.0, 0.0)).into(),
    )
    .layer(core.clone(), Length::centimetres(0.3))
    .layer(core, Length::centimetres(0.3))
    .finalise();
    let pole = C::new(2.2991976420870586, -0.7051360302342766);
    let reference = [
        [
            [
                C::new(2.99764164289990295e-02, -2.94740134182684081e-03),
                C::new(-3.39377990590316930e-03, -6.23616696555117506e-03),
                C::new(-1.10441919273346262e-01, 1.86099985033896000e-02),
                C::new(1.30019955246011287e-02, 2.23174259200711322e-02),
            ],
            [
                C::new(-2.73068705000648372e-02, 7.76784705269346343e-02),
                C::new(1.93703211052297201e-02, -1.20899435458481173e-03),
                C::new(8.14013529715418571e-02, -2.95139272378721840e-01),
                C::new(-7.03097983869111071e-02, 6.44923228243902448e-03),
            ],
            [
                C::new(-1.09580802072105549e-01, 1.53594741181662716e-02),
                C::new(1.34014625242872554e-02, 2.23754895295240480e-02),
                C::new(4.02553657670301046e-01, -8.50382225795647262e-02),
                C::new(-5.11042169553149739e-02, -7.99455886284768796e-02),
            ],
            [
                C::new(7.87735489046890586e-02, -2.96600292252464204e-01),
                C::new(-7.16198009223174697e-02, 1.01499394323405386e-02),
                C::new(-2.16251717902611440e-01, 1.12040412290947966e+00),
                C::new(2.59361415118180283e-01, -4.44993366883093683e-02),
            ],
        ],
        [
            [
                C::new(-5.78757870877315145e-02, 4.03867679088401543e-01),
                C::new(9.29843067090811853e-02, -2.45410545910794906e-02),
                C::new(1.11261808767523673e-01, -1.51295792227353765e+00),
                C::new(-3.35525795275262995e-01, 9.90951667944074271e-02),
            ],
            [
                C::new(-9.33880470455241585e-01, -6.09698815352434198e-01),
                C::new(-4.65493262113647055e-02, 2.58730679154262955e-01),
                C::new(3.62034325287856040e+00, 2.02250318658669981e+00),
                C::new(1.41850980991238773e-01, -9.45777417443846358e-01),
            ],
            [
                C::new(1.51248691829419912e-01, -1.49114872913427310e+00),
                C::new(-3.37577649228632981e-01, 1.04163274124776009e-01),
                C::new(-1.79183201152833510e-01, 5.57011012587705956e+00),
                C::new(1.21652278051894291e+00, -4.14554113934089863e-01),
            ],
            [
                C::new(3.64803685916500564e+00, 1.99264293680579074e+00),
                C::new(9.73888874840699303e-02, -9.74943567400115230e-01),
                C::new(-1.40425940304573036e+01, -6.45742665153202555e+00),
                C::new(-2.50818991546363446e-01, 3.55559053980958772e+00),
            ],
        ],
    ];
    for spectral in [true, false] {
        let k0 = if spectral {
            <HoloJ1 as SeedJet>::variable(arr0(pole), 0).unwrap()
        } else {
            jet(pole)
        };
        let beta = if spectral {
            jet(C::from(0.7))
        } else {
            <HoloJ1 as SeedJet>::variable(arr0(C::from(0.7)), 0).unwrap()
        };
        let branch = |slope| {
            let epsilon = jet(C::from(1.0)).add(&k0.scale(C::from(slope)));
            let kappa = k0
                .square()
                .multiply(&epsilon)
                .subtract(&beta.square())
                .sqrt();
            ExteriorBranch::Pair([kappa.clone(), kappa])
        };
        let exterior = ExteriorWavevectors::from_branches(Some(branch(0.03)), Some(branch(0.05)));
        let coordinates = CanonicalCoordinates::new(k0, beta);
        let evaluator =
            ComplexPlaneEvaluator::<HoloJ1, _, _>::compile(&stack, Transfer4::new()).unwrap();
        let state = evaluator
            .retain(coordinates, exterior, Channel::Coupled)
            .unwrap();
        let source = crate::CoupledPolePoint {
            layer: FiniteLayerIndex::new(0),
            depth_cm: 0.39,
        };
        let observer = crate::CoupledPolePoint {
            layer: FiniteLayerIndex::new(0),
            depth_cm: 0.17,
        };
        let variable = if spectral {
            crate::PoleVariable::K0AtFixedBeta
        } else {
            crate::PoleVariable::BetaAtFixedK0
        };
        let result = state
            .coupled_pole_residue(
                variable,
                crate::CoupledPoleOrder::Count(1),
                source,
                observer,
            )
            .unwrap();
        let expected_api = DMatrix::from_fn(4, 4, |r, c| reference[usize::from(!spectral)][r][c]);
        let actual_api = DMatrix::from_fn(4, 4, |r, c| result.residue[r][c]);
        assert!((&actual_api - &expected_api).norm() / expected_api.norm() < 1e-8);
        for order in [
            crate::CoupledPoleOrder::Unresolved,
            crate::CoupledPoleOrder::Count(2),
        ] {
            assert!(matches!(
                state.coupled_pole_residue(variable, order, source, observer),
                Err(crate::CoupledPoleError::SpectralOrder(_))
            ));
        }
        let wrong = if spectral {
            crate::PoleVariable::BetaAtFixedK0
        } else {
            crate::PoleVariable::K0AtFixedBeta
        };
        assert!(matches!(
            state.coupled_pole_residue(wrong, crate::CoupledPoleOrder::Count(1), source, observer),
            Err(crate::CoupledPoleError::InvalidSpectralSeed)
        ));
        let workspace = state.workspace();
        let retained = workspace.retained.as_ref().unwrap();
        let system = &retained.modal.system;
        let n = sample_matrices(system).remove(0);
        let dn = DMatrix::from_fn(4, 4, |r, c| system.get(r, c).first()[()]);
        let svd = n.clone().svd(true, true);
        let min = svd.singular_values.imin();
        let v = svd.v_t.unwrap().row(min).adjoint();
        let w = svd.u.unwrap().column(min).adjoint();
        let denominator = (&w * &dn * &v)[(0, 0)];
        assert!(denominator.norm() > 1e-8);
        let inverse_residue = &v * &w / denominator;
        let generator = &retained.layers[0].0.generator;
        let propagator = |z| sample_matrices(&exponential(&generator.scale(C::i() * z))).remove(0);
        let left = sample_matrices(&workspace.solution.context().left.outgoing).remove(0);
        let residue = -propagator(0.17) * left * inverse_residue.rows(0, 2) * propagator(-0.39);
        assert!(residue.norm() > 0.1);
        let expected = DMatrix::from_fn(4, 4, |r, c| reference[usize::from(!spectral)][r][c]);
        let error = (&residue - &expected).norm() / expected.norm();
        assert!(error < 1e-8, "spectral={spectral} residue error={error:e}");
        eprintln!("spectral={spectral} residue error={error:e}");
        let candidate = workspace.mode().unwrap();
        let solution = workspace.mode_solution(&candidate);
        let fields = solution
            .fields(
                StackRegion::Layer(FiniteLayerIndex::new(0)),
                &jet(C::from(0.17)),
            )
            .unwrap();
        assert!(fields.iter().flatten().all(|entry| entry.all_finite()));
        let tangential = |fields: [[HoloJ1; 3]; 2]| {
            [
                fields[0][0].value()[()],
                fields[1][1].value()[()],
                fields[0][1].value()[()],
                -fields[1][0].value()[()],
            ]
        };
        let mut field_scale = 0.0_f64;
        for (side, depth) in [
            (StackRegion::LeftExterior, 0.0),
            (StackRegion::RightExterior, 0.6),
        ] {
            let inside = tangential(
                solution
                    .fields(
                        StackRegion::Layer(FiniteLayerIndex::new(0)),
                        &jet(C::from(depth)),
                    )
                    .unwrap(),
            );
            let outside = tangential(solution.fields(side, &jet(C::from(0.0))).unwrap());
            for (a, b) in inside.into_iter().zip(outside) {
                field_scale = field_scale.max(a.norm());
                assert!((a - b).norm() < 1e-9 * a.norm().max(1.0));
            }
        }
        assert!(field_scale > 0.0);

        let split =
            ComplexPlaneEvaluator::<HoloJ1, _, _>::compile(&split_stack, Transfer4::new()).unwrap();
        let split_state = split
            .retain(
                state.coordinates().clone(),
                state.exterior().clone(),
                Channel::Coupled,
            )
            .unwrap();
        let split_source = crate::CoupledPolePoint {
            layer: FiniteLayerIndex::new(1),
            depth_cm: 0.09,
        };
        let split_result = split_state
            .coupled_pole_residue(
                variable,
                crate::CoupledPoleOrder::Count(1),
                split_source,
                observer,
            )
            .unwrap();
        let split_matrix = DMatrix::from_fn(4, 4, |r, c| split_result.residue[r][c]);
        assert!((&split_matrix - &expected_api).norm() / expected_api.norm() < 1e-8);

        // The same root must be accepted by both characteristics.
        let scatter = ComplexPlaneEvaluator::<HoloJ1, _, _>::compile(
            &stack,
            Scatter4::continued_from(pole, C::from(0.7)),
        )
        .unwrap();
        let scatter_state = scatter
            .retain(
                state.coordinates().clone(),
                state.exterior().clone(),
                Channel::Coupled,
            )
            .unwrap();
        let scatter_result = scatter_state
            .coupled_pole_residue(
                variable,
                crate::CoupledPoleOrder::Count(1),
                source,
                observer,
            )
            .unwrap();
        let scatter_matrix = DMatrix::from_fn(4, 4, |r, c| scatter_result.residue[r][c]);
        assert!((&scatter_matrix - &expected_api).norm() / expected_api.norm() < 1e-8);
        assert!(
            scatter
                .checked_determinant(state.coordinates(), state.exterior(), Channel::Coupled)
                .unwrap()
                .value()
                .value()[()]
                .norm()
                < 1e-9
        );
    }
}

use super::matrix::Matrix;
use crate::test_support::jet::HoloJB2 as B;
use crate::{ComplexPlane, ConstitutiveError, ConstitutiveTensor, TensorConstitutiveLift};

#[derive(Clone)]
struct DerivativeMaterial {
    tensor: [[B; 3]; 3],
    slope: B,
    separable: bool,
}
impl TensorConstitutiveLift<ComplexPlane, DerivativeMaterial> for B {
    fn constitutive_tensors(
        _: StackRegion,
        material: &DerivativeMaterial,
        k0: &Self,
    ) -> Result<[ConstitutiveTensor<Self>; 2], ConstitutiveError> {
        let epsilon = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                if r == c {
                    material.tensor[r][c].add(&material.slope.multiply(k0))
                } else {
                    material.tensor[r][c].clone()
                }
            })
        });
        Ok([
            ConstitutiveTensor::Full(epsilon),
            ConstitutiveTensor::Isotropic(bconstant(C::from(1.))),
        ])
    }
    fn is_separable(material: &DerivativeMaterial) -> bool {
        material.separable
    }
}
fn bconstant(value: C) -> B {
    <B as SeedJet>::constant(arr0(value))
}
fn physical(value: f64, rate: f64) -> B {
    B::from_components(
        arr0(C::from(value)),
        arr0(C::from(0.)),
        arr0(C::from(rate)),
        arr0(C::from(0.)),
        arr0(C::from(0.)),
        arr0(C::from(0.)),
    )
}

#[test]
fn coupled_physical_pole_field_and_residue_rates_match_independent_step_sweeps() {
    use super::pole::{basis_at, matching};
    use crate::input::{CanonicalStack, canonical::CanonicalLayer};
    // Golden values are generated by coupled_reference.py, which integrates
    // a value-only Maxwell ODE and re-solves the pole at every physical step.
    struct DerivativeReference {
        spectral: bool,
        parameter: &'static str,
        pole: C,
        residue: [[C; 4]; 4],
        field: [C; 6],
        normalisation: C,
    }
    let golden = include!("a03_derivative_reference.rs");
    let (sx, cx) = 0.45_f64.sin_cos();
    let (sz, cz) = 0.3_f64.sin_cos();
    let rotation = [
        [cz, -sz * cx, sz * sx],
        [sz, cz * cx, -cz * sx],
        [0., sx, cx],
    ];
    let tensor: [[f64; 3]; 3] = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            (0..3)
                .map(|k| rotation[r][k] * [4., 5., 6.][k] * rotation[c][k])
                .sum()
        })
    });
    let pole = C::new(2.2991976420870586, -0.7051360302342766);
    for spectral in [true, false] {
        for parameter in ["width", "tensor", "exterior"] {
            let record = golden
                .iter()
                .find(|r| r.spectral == spectral && r.parameter == parameter)
                .unwrap();
            let k0 = if spectral {
                B::variable_axis0(arr0(pole))
            } else {
                bconstant(pole)
            };
            let beta = if spectral {
                bconstant(C::from(0.7))
            } else {
                B::variable_axis0(arr0(C::from(0.7)))
            };
            let ext = |slope, rate| DerivativeMaterial {
                tensor: std::array::from_fn(|r| {
                    std::array::from_fn(|c| bconstant(C::from(f64::from(r == c))))
                }),
                slope: physical(slope, rate),
                separable: true,
            };
            let left = ext(0.03, f64::from(parameter == "exterior"));
            let right = ext(0.05, 0.);
            let core = DerivativeMaterial {
                tensor: std::array::from_fn(|r| {
                    std::array::from_fn(|c| {
                        physical(
                            tensor[r][c],
                            if parameter == "tensor" {
                                rotation[r][1] * rotation[c][1]
                            } else {
                                0.
                            },
                        )
                    })
                }),
                slope: bconstant(C::from(0.)),
                separable: false,
            };
            let width = physical(0.6, f64::from(parameter == "width"));
            let stack = CanonicalStack::new(
                left.clone(),
                right.clone(),
                vec![CanonicalLayer::new(core, width)],
            );
            let branch = |material: &DerivativeMaterial| {
                let epsilon = bconstant(C::from(1.)).add(&material.slope.multiply(&k0));
                let q = k0
                    .square()
                    .multiply(&epsilon)
                    .subtract(&beta.square())
                    .sqrt();
                ExteriorBranch::Pair([q.clone(), q])
            };
            let exterior =
                ExteriorWavevectors::from_branches(Some(branch(&left)), Some(branch(&right)));
            let evaluator =
                ComplexPlaneEvaluator::<B, _, _>::from_canonical_stack(stack, Transfer4::new());
            let state = evaluator
                .retain(
                    CanonicalCoordinates::new(k0, beta),
                    exterior,
                    Channel::Coupled,
                )
                .unwrap();
            let workspace = state.workspace();
            let source = crate::CoupledPolePoint {
                layer: FiniteLayerIndex::new(0),
                depth_cm: 0.39,
            };
            let observer = crate::CoupledPolePoint {
                layer: FiniteLayerIndex::new(0),
                depth_cm: 0.17,
            };
            let n = matching(workspace, source).unwrap();
            let det = n.determinant();
            let pole_rate = -det.axis1()[()] / det.axis0()[()];
            let along = |value: &B| {
                HoloJ1::from_parts(
                    value.value().clone(),
                    value.axis1() + &value.axis0().mapv(|x| x * pole_rate),
                )
            };
            let den = HoloJ1::from_parts(
                det.axis0().clone(),
                det.axis0_axis1() + &det.axis0_axis0().mapv(|x| x * pole_rate),
            );
            let observer_basis = basis_at(workspace, observer, true).unwrap();
            let numerator = observer_basis
                .multiply(&n.adjugate().rows_in(0..2))
                .scale(-C::from(1.));
            let residue: Matrix<HoloJ1> = numerator.map(&along).scale_by(&den.reciprocal());
            let physical_norm = residue.get(2, 2).reciprocal();
            // Exercise the existing frozen-border recovery on the moving pole.
            let (v, _) = super::modal::null_vector(&n.map(&along)).unwrap();
            let field = observer_basis.map(&along).multiply(&v.rows_in(0..2));
            let gauge = field.get(2, 0).reciprocal();
            let field = workspace.retained.as_ref().unwrap().layers[0]
                .0
                .field_map(Channel::Coupled)
                .map(&along)
                .multiply(&field.scale_by(&gauge));
            let expected_pole = record.pole;
            assert!((pole_rate - expected_pole).norm() / expected_pole.norm().max(1.) < 2e-6);
            let actual = DMatrix::from_fn(4, 4, |r, c| residue.get(r, c).first()[()]);
            let expected = DMatrix::from_fn(4, 4, |r, c| record.residue[r][c]);
            let error = (&actual - &expected).norm() / expected.norm().max(1.);
            assert!(
                error < 3e-6,
                "{spectral} {parameter} residue rate {error:e}"
            );
            let field_error = (0..6)
                .map(|r| (field.get(r, 0).first()[()] - record.field[r]).norm_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(
                field_error < 3e-6,
                "{spectral} {parameter} field rate {field_error:e}"
            );
            let expected_norm = record.normalisation;
            assert!(
                (physical_norm.first()[()] - expected_norm).norm() / expected_norm.norm().max(1.)
                    < 3e-6
            );
            eprintln!(
                "spectral={spectral} parameter={parameter} residue_rate_error={error:e} field_rate_error={field_error:e}"
            );
        }
    }
}

/// Manual cost sample, without compilation or discovery. Run with --ignored --nocapture.
#[test]
#[ignore = "manual single-process performance sample"]
fn coupled_pole_residue_cost_sample() {
    let constant = |e| LinearDispersion::new(e, 0., 1., 0.);
    let (sx, cx) = 0.45_f64.sin_cos();
    let (sz, cz) = 0.3_f64.sin_cos();
    let rotation = Rotation::from_matrix([
        [cz, -sz * cx, sz * sx],
        [sz, cz * cx, -cz * sx],
        [0., sx, cx],
    ])
    .unwrap();
    let stack = Stack::builder(
        AnalyticalMaterialHandle::new(LinearDispersion::new(1., 0.03, 1., 0.)).into(),
        AnalyticalMaterialHandle::new(LinearDispersion::new(1., 0.05, 1., 0.)).into(),
    )
    .layer(
        principal_region([constant(4.), constant(5.), constant(6.)], rotation),
        Length::centimetres(0.6),
    )
    .finalise();
    let k0 =
        <HoloJ1 as SeedJet>::variable(arr0(C::new(2.2991976420870586, -0.7051360302342766)), 0)
            .unwrap();
    let beta = jet(C::from(0.7));
    let branch = |slope| {
        let q = k0
            .square()
            .multiply(&jet(C::from(1.)).add(&k0.scale(C::from(slope))))
            .subtract(&beta.square())
            .sqrt();
        ExteriorBranch::Pair([q.clone(), q])
    };
    let exterior = ExteriorWavevectors::from_branches(Some(branch(0.03)), Some(branch(0.05)));
    let evaluator =
        ComplexPlaneEvaluator::<HoloJ1, _, _>::compile(&stack, Transfer4::new()).unwrap();
    let state = evaluator
        .retain(
            CanonicalCoordinates::new(k0, beta),
            exterior,
            Channel::Coupled,
        )
        .unwrap();
    let point = |depth_cm| crate::CoupledPolePoint {
        layer: FiniteLayerIndex::new(0),
        depth_cm,
    };
    let repeats = 2000;
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        std::hint::black_box(state.workspace().mode().unwrap());
    }
    eprintln!(
        "mode recovery ns/call = {}",
        start.elapsed().as_nanos() / repeats
    );
    let mode = state.workspace().mode().unwrap();
    let solution = state.workspace().mode_solution(&mode);
    let depth = jet(C::from(0.17));
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        std::hint::black_box(
            solution
                .fields(StackRegion::Layer(FiniteLayerIndex::new(0)), &depth)
                .unwrap(),
        );
    }
    eprintln!(
        "six field components ns/call = {}",
        start.elapsed().as_nanos() / repeats
    );
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        std::hint::black_box(
            state
                .coupled_pole_residue(
                    crate::PoleVariable::K0AtFixedBeta,
                    crate::CoupledPoleOrder::Count(1),
                    point(0.39),
                    point(0.17),
                )
                .unwrap(),
        );
    }
    eprintln!(
        "source-jump residue ns/call = {}",
        start.elapsed().as_nanos() / repeats
    );
}

#[test]
fn coupled_pole_actual_left_null_residual_survives_ulp_width_perturbations() {
    use crate::{CoupledPoleOrder, CoupledPolePoint, PoleVariable, material::Constant};
    for optical in [false, true] {
        let (k0, beta, width_m, zs, observers) = if optical {
            (
                24000_f64,
                3908154.005915595_f64 * 0.01,
                6e-7_f64,
                3.9e-7_f64,
                [1.7e-7, 4.7e-7],
            )
        } else {
            (
                2.4_f64,
                390.8154005915595_f64 * 0.01,
                0.006_f64,
                0.0039_f64,
                [0.0017, 0.0047],
            )
        };
        for bits in [
            width_m.to_bits() - 1,
            width_m.to_bits(),
            width_m.to_bits() + 1,
        ] {
            let width = f64::from_bits(bits);
            let stack = Stack::from_analytical_materials(Constant::vacuum(), Constant::vacuum())
                .analytical_layer(Constant::dielectric(4.), Length::centimetres(width * 100.))
                .finalise();
            let k = jet(C::from(k0));
            let b = <HoloJ1 as SeedJet>::variable(arr0(C::from(beta)), 0).unwrap();
            let anchor = C::new(0., (beta * beta - k0 * k0).sqrt());
            let q = k
                .square()
                .subtract(&b.square())
                .scale(C::from(1.) / (anchor * anchor))
                .sqrt()
                .scale(anchor);
            let branch = ExteriorBranch::Pair([q.clone(), q]);
            let exterior = ExteriorWavevectors::from_branches(Some(branch.clone()), Some(branch));
            let point = |z| CoupledPolePoint {
                layer: FiniteLayerIndex::new(0),
                depth_cm: z * 100.,
            };
            let source = point(zs);
            macro_rules! check {
                ($backend:expr)=>{{
                    let evaluator=ComplexPlaneEvaluator::<HoloJ1,_,_>::compile(&stack,$backend).unwrap();
                    let state=evaluator.retain(crate::CanonicalCoordinates::new(k.clone(),b.clone()),exterior.clone(),Channel::Coupled).unwrap();
                    for zo in observers {
                        let r=state.coupled_pole_residue(PoleVariable::BetaAtFixedK0,CoupledPoleOrder::Count(1),source,point(zo)).unwrap();
                        let n=sample_matrices(&super::pole::matching(state.workspace(),source).unwrap()).remove(0);
                        let w=DMatrix::from_row_slice(1,4,&r.left_source);
                        let measured=(&w*&n).norm()/(w.norm()*n.norm());
                        let q=(4.*k0*k0-beta*beta).sqrt();let alpha=(beta*beta-k0*k0).sqrt();
                        let u=(q*source.depth_cm).cos()+alpha/q*(q*source.depth_cm).sin();
                        let du=-q*(q*source.depth_cm).sin()+alpha*(q*source.depth_cm).cos();
                        let h=C::new(0.,-du/k0);
                        let analytic=(r.left_source[2]*u+r.left_source[3]*h).norm()/(w.norm()*(u*u+h.norm_sqr()).sqrt());
                        eprintln!("optical={optical}, width_m={width:?}, observer_m={zo}, reported={:e}, measured_left={measured:e}, independent_left={analytic:e}",r.relative_boundary_defect);
                        assert!(measured < 1e-10,"reported singular value is not an actual left-null residual: {measured:e}");
                        assert!(analytic < 1e-10,"independent Maxwell outgoing-null residual: {analytic:e}");
                        // Independent scalar Helmholtz/Wronskian electric dyad,
                        // with beta-SI residue conversion (Z0 cancels for TE yy).
                        let physical_yy=C::i()/k0*r.residue[2][3];
                        let expected_yy=if zo==observers[0] {0.18565857778270825} else {0.1766784698509101};
                        assert!((physical_yy-C::from(expected_yy)).norm()<1e-8);

                        if optical && bits==width_m.to_bits()+1 {
                            let target=DMatrix::from_fn(4,4,|row,col|r.residue[row][col]);
                            for radius in [20.,10.] {for count in [16,32] {
                                let mut integral=DMatrix::<C>::zeros(4,4);
                                for index in 0..count {
                                    let phase=(C::i()*std::f64::consts::TAU*f64::from(index)/f64::from(count)).exp();
                                    let beta_jet=<HoloJ1 as SeedJet>::variable(arr0(C::from(beta)+radius*phase),0).unwrap();
                                    let q=k.square().subtract(&beta_jet.square()).scale(C::from(1.)/(anchor*anchor)).sqrt().scale(anchor);
                                    let pair=ExteriorBranch::Pair([q.clone(),q]);
                                    let ext=ExteriorWavevectors::from_branches(Some(pair.clone()),Some(pair));
                                    let sampled=evaluator.retain(CanonicalCoordinates::new(k.clone(),beta_jet),ext,Channel::Coupled).unwrap();
                                    for col in 0..4 {
                                        let mut jump=[C::from(0.);4];jump[col]=C::from(1.);
                                        let value=sampled.coupled_source_jump_response(source,point(zo),jump).unwrap();
                                        for row in 0..4 {integral[(row,col)]+=radius*phase*value.tangential_state[row]/f64::from(count);}
                                    }
                                }
                                let error=(&integral-&target).norm()/target.norm().max(1e-12);
                                eprintln!("all16 contour radius_cm={radius}, nodes={count}, error={error:e}");
                                assert!(error<1e-6);
                            }}
                            let jump=[C::new(0.3,0.7),C::new(-0.2,0.4),C::new(0.9,-0.3),C::new(-0.1,-0.5)];
                            let expected=&target*DMatrix::from_column_slice(4,1,&jump);
                            let mut best=f64::INFINITY;
                            for distance in [1.,0.1,0.01,0.001] {
                                let offset=C::new(0.6,0.8)*distance;
                                let beta_jet=<HoloJ1 as SeedJet>::variable(arr0(C::from(beta)+offset),0).unwrap();
                                let q=k.square().subtract(&beta_jet.square()).scale(C::from(1.)/(anchor*anchor)).sqrt().scale(anchor);
                                let pair=ExteriorBranch::Pair([q.clone(),q]);
                                let sampled=evaluator.retain(CanonicalCoordinates::new(k.clone(),beta_jet),ExteriorWavevectors::from_branches(Some(pair.clone()),Some(pair)),Channel::Coupled).unwrap();
                                let value=sampled.coupled_source_jump_response(source,point(zo),jump).unwrap();
                                let actual=DMatrix::from_column_slice(4,1,&value.tangential_state)*offset;
                                best=best.min((&actual-&expected).norm()/expected.norm().max(1e-12));
                            }
                            eprintln!("ULP-case best near-pole error={best:e}");
                            assert!(best<1e-6);
                        }

                    }
                }};
            }
            check!(Transfer4::new());
            check!(Scatter4::new());
        }
    }
}
