//! Independent Maxwell-system references for the public source-jump operation.
use crate::{
    AnalyticalMaterialHandle, AnalyticalTensorStack, CanonicalCoordinates, Channel,
    ComplexPlaneEvaluator, CoupledPoleError, CoupledPoleOrder, CoupledPolePoint,
    CoupledSourceJumpError, CoupledSourceJumpResponse, ExteriorBranch, ExteriorWavevectors,
    FiniteLayerIndex, ModeJet1, PoleVariable, Rotation, ScalarAlgebra, Scatter4, SeedJet, Stack,
    Transfer4,
    test_support::materials::{LinearDispersion, principal_region},
};
use lamina_units::Length;
use nalgebra::{Matrix3, Matrix4, SMatrix, Vector3, Vector4};
use ndarray::{Ix0, arr0};
use num_complex::Complex64 as C;
use std::time::Instant;
type J = ModeJet1<C, Ix0>;
fn jet(v: C) -> J {
    <J as SeedJet>::constant(arr0(v))
}

#[derive(Clone)]
struct Fixture {
    epsilon: [f64; 3],
    mu: [f64; 3],
    rotation: Matrix3<f64>,
    left: [f64; 2],
    right: [f64; 2],
}
impl Fixture {
    fn homogeneous() -> Self {
        Self {
            epsilon: [2.25; 3],
            mu: [1.; 3],
            rotation: Matrix3::identity(),
            left: [2.25, 0.],
            right: [2.25, 0.],
        }
    }
    fn tensor() -> Self {
        let (sx, cx) = 0.45_f64.sin_cos();
        let (sz, cz) = 0.3_f64.sin_cos();
        Self {
            epsilon: [4., 5., 6.],
            mu: [1.; 3],
            rotation: Matrix3::new(cz, -sz * cx, sz * sx, sz, cz * cx, -cz * sx, 0., sx, cx),
            left: [1., 0.03],
            right: [1., 0.05],
        }
    }
    fn stack(&self, split: bool) -> AnalyticalTensorStack<C> {
        let rotation = Rotation::from_matrix(std::array::from_fn(|r| {
            std::array::from_fn(|c| self.rotation[(r, c)])
        }))
        .unwrap();
        let medium = principal_region(
            std::array::from_fn(|i| LinearDispersion::new(self.epsilon[i], 0., self.mu[i], 0.)),
            rotation,
        );
        let left = AnalyticalMaterialHandle::new(LinearDispersion::new(
            self.left[0],
            self.left[1],
            1.,
            0.,
        ));
        let right = AnalyticalMaterialHandle::new(LinearDispersion::new(
            self.right[0],
            self.right[1],
            1.,
            0.,
        ));
        let builder = Stack::builder(left.into(), right.into());
        if split {
            builder
                .layer(medium.clone(), Length::centimetres(0.3))
                .layer(medium, Length::centimetres(0.3))
                .finalise()
        } else {
            builder.layer(medium, Length::centimetres(0.6)).finalise()
        }
    }
    fn exterior(&self, k0: &J, beta: &J) -> ExteriorWavevectors<J> {
        let branch = |[e0, slope]: [f64; 2]| {
            let e = jet(C::from(e0)).add(&k0.scale(C::from(slope)));
            let q = k0.square().multiply(&e).subtract(&beta.square()).sqrt();
            ExteriorBranch::Pair([q.clone(), q])
        };
        ExteriorWavevectors::from_branches(Some(branch(self.left)), Some(branch(self.right)))
    }
    fn tensors(&self) -> (Matrix3<C>, Matrix3<C>) {
        let r = self.rotation.map(C::from);
        (
            r * Matrix3::from_diagonal(&Vector3::from(self.epsilon.map(C::from))) * r.transpose(),
            r * Matrix3::from_diagonal(&Vector3::from(self.mu.map(C::from))) * r.transpose(),
        )
    }
}
fn point(global: f64, split: bool) -> CoupledPolePoint {
    let right = split && global > 0.3;
    CoupledPolePoint {
        layer: FiniteLayerIndex::new(usize::from(right)),
        depth_cm: global - if right { 0.3 } else { 0. },
    }
}
#[allow(clippy::too_many_arguments)] // Explicit independent fixture coordinates and backend controls.
fn response(
    f: &Fixture,
    k0: C,
    beta: C,
    zs: f64,
    zo: f64,
    j: [C; 4],
    scatter: bool,
    split: bool,
) -> Result<CoupledSourceJumpResponse, CoupledSourceJumpError> {
    let stack = f.stack(split);
    let k = jet(k0);
    let b = jet(beta);
    let exterior = f.exterior(&k, &b);
    let coordinates = CanonicalCoordinates::new(k, b);
    macro_rules! run {
        ($backend:expr) => {{
            let evaluator = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, $backend).unwrap();
            let state = evaluator
                .retain(coordinates, exterior, Channel::Coupled)
                .unwrap();
            state.coupled_source_jump_response(point(zs, split), point(zo, split), j)
        }};
    }
    if scatter {
        run!(Scatter4::new())
    } else {
        run!(Transfer4::new())
    }
}
// Independent Cartesian Maxwell rows, not core's generator or projectors.
fn generator(e: &Matrix3<C>, m: &Matrix3<C>, k: C, b: C) -> Matrix4<C> {
    Matrix4::from_fn(|row, column| {
        let mut t = Vector4::zeros();
        t[column] = C::from(1.);
        let hx = -t[3];
        let hy = t[1];
        let ez = (-b * hy / k - e[(2, 0)] * t[0] - e[(2, 1)] * t[2]) / e[(2, 2)];
        let hz = (b * t[2] / k - m[(2, 0)] * hx - m[(2, 1)] * hy) / m[(2, 2)];
        let electric = e * Vector3::new(t[0], t[2], ez);
        let magnetic = m * Vector3::new(hx, hy, hz);
        [
            b * ez + k * magnetic[1],
            k * electric[0],
            -k * magnetic[0],
            k * electric[1] - b * hz,
        ][row]
    })
}
// Independently scaled Taylor exponential; core uses a separately implemented fixed-degree jet Taylor kernel.
fn propagate(a: &Matrix4<C>, distance: f64) -> Matrix4<C> {
    let z = a * C::new(0., distance);
    let norm = z
        .column_iter()
        .map(|v| v.iter().map(|x| x.norm()).sum::<f64>())
        .fold(0., f64::max);
    let squares = norm.max(1.).log2().ceil() as i32;
    let scaled = z * C::from(2_f64.powi(-squares));
    let mut term = Matrix4::identity();
    let mut sum = term;
    for n in 1..100 {
        term = term * scaled * C::from(1. / f64::from(n));
        sum += term;
        if term.norm() < 1e-17 {
            break;
        }
    }
    for _ in 0..squares {
        sum = sum * sum;
    }
    sum
}
fn independent(f: &Fixture, k: C, b: C, zs: f64, zo: f64, j: [C; 4]) -> Vector4<C> {
    let (e, m) = f.tensors();
    let a = generator(&e, &m, k, b);
    let exterior = |[e0, slope]: [f64; 2], sign: f64| {
        let epsilon = C::from(e0) + slope * k;
        let kz = (epsilon * k * k - b * b).sqrt() * sign;
        SMatrix::<C, 4, 2>::from_columns(&[
            Vector4::new(kz / (epsilon * k), C::from(1.), C::from(0.), C::from(0.)),
            Vector4::new(C::from(0.), C::from(0.), C::from(1.), kz / k),
        ])
    };
    let left = exterior(f.left, -1.);
    let right = exterior(f.right, 1.);
    let l = propagate(&a, zs) * left;
    let r = propagate(&a, zs - 0.6) * right;
    let n = Matrix4::from_columns(&[
        l.column(0).into_owned(),
        l.column(1).into_owned(),
        -r.column(0),
        -r.column(1),
    ]);
    let coefficients = n.lu().solve(&-Vector4::from(j)).unwrap();
    if zo < zs {
        propagate(&a, zo) * left * coefficients.fixed_rows::<2>(0)
    } else {
        propagate(&a, zo - 0.6) * right * coefficients.fixed_rows::<2>(2)
    }
}
fn jump() -> [C; 4] {
    [
        C::new(0.3, 0.7),
        C::new(-0.2, 0.4),
        C::new(0.9, -0.3),
        C::new(-0.1, -0.5),
    ]
}
fn close(a: &Vector4<C>, b: &Vector4<C>, rtol: f64) {
    let scale = b.norm().max(1e-12);
    assert!(
        (a - b).norm() < rtol * scale,
        "relative error {}",
        (a - b).norm() / scale
    );
}
#[test]
fn source_jump_homogeneous_matches_analytic_projectors() {
    let f = Fixture::homogeneous();
    let k = C::new(2.4, -0.12);
    let b = C::new(0.7, 0.03);
    let j = jump();
    let (e, m) = f.tensors();
    let a = generator(&e, &m, k, b);
    let q = (C::from(2.25) * k * k - b * b).sqrt();
    for scatter in [false, true] {
        for zo in [0.12, 0.48] {
            let sign = if zo < 0.31 { -1. } else { 1. };
            let projector = (Matrix4::identity() + a * (C::from(sign) / q)) * C::from(0.5);
            let exact = projector
                * Vector4::from(j)
                * (C::from(sign) * (C::i() * q * (sign * (zo - 0.31))).exp());
            let actual = response(&f, k, b, 0.31, zo, j, scatter, false).unwrap();
            let values = Vector4::from(actual.tangential_state);
            close(&values, &exact, 1e-9);
            assert!((values + exact).norm() > exact.norm()); // Wrong source sign is detected.
            let conjugated = independent(&f, k, b, 0.31, zo, j.map(|v| v.conj()));
            assert!((values - conjugated).norm() > 0.1 * exact.norm());
            assert!(actual.relative_matching_margin > 64. * f64::EPSILON);
            assert_eq!(actual.k0_per_cm, k);
            assert_eq!(actual.beta_per_cm, b);
            assert_eq!(actual.jump, j);
        }
    }
}
#[test]
fn source_jump_separable_zero_components_and_jump_limit() {
    let f = Fixture::homogeneous();
    let k = C::new(2.4, -0.12);
    let b = C::new(0.7, 0.03);
    let j = [
        C::from(0.),
        C::from(0.),
        C::new(0.3, 0.2),
        C::new(-0.1, 0.4),
    ];
    for scatter in [false, true] {
        for zo in [0.12, 0.48] {
            let v = response(&f, k, b, 0.31, zo, j, scatter, false).unwrap();
            assert!(v.tangential_state[0].norm() < 1e-12);
            assert!(v.tangential_state[1].norm() < 1e-12);
        }
        let minus = response(&f, k, b, 0.31, 0.31 - 1e-8, j, scatter, false).unwrap();
        let plus = response(&f, k, b, 0.31, 0.31 + 1e-8, j, scatter, false).unwrap();
        close(
            &(Vector4::from(plus.tangential_state) - Vector4::from(minus.tangential_state)),
            &Vector4::from(j),
            1e-6,
        );
    }
}
#[test]
fn source_jump_tensor_reference_split_order_and_linearity() {
    let mut f = Fixture::tensor();
    f.mu = [1.1, 0.9, 1.2];
    let j = jump();
    let samples = [
        (C::new(2.4, -0.2), C::new(0.7, 0.03)),
        (C::new(2.45, -0.18), C::new(0.73, 0.02)),
        (C::new(2.35, -0.25), C::new(0.68, 0.05)),
    ];
    for scatter in [false, true] {
        for reverse in [false, true] {
            for i in 0..3 {
                let (k, b) = samples[if reverse { 2 - i } else { i }];
                for zo in [0.13, 0.51] {
                    let expected = independent(&f, k, b, 0.31, zo, j);
                    let actual = response(&f, k, b, 0.31, zo, j, scatter, false).unwrap();
                    close(&Vector4::from(actual.tangential_state), &expected, 1e-8);
                    let split = response(&f, k, b, 0.31, zo, j, scatter, true).unwrap();
                    close(&Vector4::from(split.tangential_state), &expected, 1e-8);
                }
            }
        }
    }
    let k = samples[0].0;
    let b = samples[0].1;
    let a = C::new(0.3, -0.7);
    let d = C::new(-0.2, 0.4);
    let j2 = j.map(|v| v.conj());
    let sum = std::array::from_fn(|i| a * j[i] + d * j2[i]);
    let one = Vector4::from(
        response(&f, k, b, 0.31, 0.13, j, true, false)
            .unwrap()
            .tangential_state,
    );
    let two = Vector4::from(
        response(&f, k, b, 0.31, 0.13, j2, true, false)
            .unwrap()
            .tangential_state,
    );
    let total = Vector4::from(
        response(&f, k, b, 0.31, 0.13, sum, true, false)
            .unwrap()
            .tangential_state,
    );
    close(&total, &(one * a + two * d), 1e-9);
}
#[test]
fn source_jump_failures_preserve_pole_checks() {
    let f = Fixture::tensor();
    let stack = f.stack(false);
    let k0 = jet(C::new(2.4, -0.2));
    let beta = <J as SeedJet>::variable(arr0(C::from(0.7)), 0).unwrap();
    let ext = f.exterior(&k0, &beta);
    let eval = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, Scatter4::new()).unwrap();
    let state = eval
        .retain(CanonicalCoordinates::new(k0, beta), ext, Channel::Coupled)
        .unwrap();
    let source = point(0.31, false);
    let observer = point(0.13, false);
    let mut unsupported = state.workspace().clone();
    unsupported.retained = None;
    assert!(matches!(
        unsupported.source_jump_response(source, observer, jump()),
        Err(CoupledSourceJumpError::AnalyticBasis(
            CoupledPoleError::UnsupportedWorkspace
        ))
    ));
    // A synthetic retained generator forces a one-row exponential growth
    // and directional rank loss. The existing analytic basis guard must win.
    let mut rank_lost = state.workspace().clone();
    rank_lost.retained.as_mut().unwrap().layers[0].0.generator =
        super::matrix::Matrix::from_fn(4, 4, |r, c| {
            jet(if r == 0 && c == 0 {
                C::new(0., -300.)
            } else {
                C::from(0.)
            })
        });
    assert!(matches!(
        rank_lost.source_jump_response(source, observer, jump()),
        Err(CoupledSourceJumpError::AnalyticBasis(
            CoupledPoleError::UnusableBasis
        ))
    ));
    assert!(matches!(
        state.coupled_source_jump_response(source, observer, [C::new(f64::NAN, 0.); 4]),
        Err(CoupledSourceJumpError::NonFiniteInput)
    ));
    assert!(matches!(
        state.coupled_source_jump_response(source, source, jump()),
        Err(CoupledSourceJumpError::CoincidentPoints)
    ));
    for bad in [
        point(0., false),
        point(0.6, false),
        CoupledPolePoint {
            layer: FiniteLayerIndex::new(99),
            depth_cm: 0.1,
        },
        point(f64::NAN, false),
    ] {
        assert!(matches!(
            state.coupled_source_jump_response(source, bad, jump()),
            Err(CoupledSourceJumpError::AnalyticBasis(
                CoupledPoleError::InvalidPoint
            ))
        ));
    }
    assert!(matches!(
        state.coupled_pole_residue(
            PoleVariable::BetaAtFixedK0,
            CoupledPoleOrder::Count(2),
            source,
            observer
        ),
        Err(CoupledPoleError::SpectralOrder(_))
    ));
    assert!(matches!(
        state.coupled_pole_residue(
            PoleVariable::K0AtFixedBeta,
            CoupledPoleOrder::Count(1),
            source,
            observer
        ),
        Err(CoupledPoleError::InvalidSpectralSeed)
    ));
}
#[test]
fn source_jump_contours_and_near_pole_limits_recover_existing_residue() {
    let f = Fixture::tensor();
    let stack = f.stack(false);
    let pole = C::new(2.2991976420870586, -0.7051360302342766);
    let beta = C::from(0.7);
    let j = jump();
    let started = Instant::now();
    let mut max_contour_error = 0_f64;
    let mut min_margin = 1_f64;
    for variable in [PoleVariable::K0AtFixedBeta, PoleVariable::BetaAtFixedK0] {
        // Refine the rounded accepted fixture locally; a pole-centre error
        // divided by the offset otherwise dominates the shrinking-limit test.
        let (mut pole, mut beta) = (pole, beta);
        for _ in 0..3 {
            let (k, b) = match variable {
                PoleVariable::K0AtFixedBeta => {
                    (<J as SeedJet>::variable(arr0(pole), 0).unwrap(), jet(beta))
                }
                PoleVariable::BetaAtFixedK0 => {
                    (jet(pole), <J as SeedJet>::variable(arr0(beta), 0).unwrap())
                }
            };
            let ext = f.exterior(&k, &b);
            let eval = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, Scatter4::new()).unwrap();
            let state = eval
                .retain(CanonicalCoordinates::new(k, b), ext, Channel::Coupled)
                .unwrap();
            let det = super::pole::matching(state.workspace(), point(0.39, false))
                .unwrap()
                .determinant();
            let correction = det.value()[()] / det.first()[()];
            match variable {
                PoleVariable::K0AtFixedBeta => pole -= correction,
                PoleVariable::BetaAtFixedK0 => beta -= correction,
            }
        }
        println!("{variable:?} refined k0={pole}, beta={beta}");
        let (k, b) = match variable {
            PoleVariable::K0AtFixedBeta => {
                (<J as SeedJet>::variable(arr0(pole), 0).unwrap(), jet(beta))
            }
            PoleVariable::BetaAtFixedK0 => {
                (jet(pole), <J as SeedJet>::variable(arr0(beta), 0).unwrap())
            }
        };
        let ext = f.exterior(&k, &b);
        let eval = ComplexPlaneEvaluator::<J, _, _>::compile(&stack, Scatter4::new()).unwrap();
        let state = eval
            .retain(CanonicalCoordinates::new(k, b), ext, Channel::Coupled)
            .unwrap();
        for zo in [0.17, 0.47] {
            let residue = state
                .coupled_pole_residue(
                    variable,
                    CoupledPoleOrder::Count(1),
                    point(0.39, false),
                    point(zo, false),
                )
                .unwrap();
            let target = Matrix4::from_fn(|r, c| residue.residue[r][c]) * Vector4::from(j);
            let sample = |offset: C, scatter: bool| {
                let (k, b) = match variable {
                    PoleVariable::K0AtFixedBeta => (pole + offset, beta),
                    PoleVariable::BetaAtFixedK0 => (pole, beta + offset),
                };
                response(&f, k, b, 0.39, zo, j, scatter, false).unwrap()
            };
            for scatter in [false, true] {
                for radius in [0.02, 0.01] {
                    for count in [32, 64] {
                        let mut integral = Vector4::zeros();
                        for n in 0..count {
                            let unit = (C::i() * std::f64::consts::TAU * f64::from(n)
                                / f64::from(count))
                            .exp();
                            let v = sample(radius * unit, scatter);
                            min_margin = min_margin.min(v.relative_matching_margin);
                            integral += Vector4::from(v.tangential_state)
                                * (radius * unit / f64::from(count));
                        }
                        let error = (integral - target).norm() / target.norm().max(1e-12);
                        max_contour_error = max_contour_error.max(error);
                        assert!(error < 1e-6, "contour error {error}");
                    }
                }
            }
            let mut errors = Vec::new();
            for magnitude in [1e-3, 1e-4, 1e-5, 1e-6, 3e-7, 1e-7] {
                let offset = C::new(0.6, 0.8) * magnitude;
                let v = sample(offset, true);
                errors.push(
                    (Vector4::from(v.tangential_state) * offset - target).norm()
                        / target.norm().max(1e-12),
                );
            }
            assert!(
                errors.iter().copied().fold(f64::INFINITY, f64::min) < 1e-6,
                "near-pole errors {errors:?}"
            );
            assert!(errors.last().unwrap() < &(errors[0] * 0.01));
            println!("{variable:?}, observer {zo} cm, near-pole scaled errors {errors:?}");
        }
    }
    println!(
        "contour_max_scaled_error={max_contour_error:e}, minimum_matching_margin={min_margin:e}, elapsed_seconds={}",
        started.elapsed().as_secs_f64()
    );
}

/// Fixed consumer poles: recovery must not move or re-refine the coordinates.
#[test]
fn rotated_dielectric_fixed_poles_reconstruct_with_both_backends() {
    for (theta, neff) in [
        (30_f64, 1.539037019415374),
        (60., 1.9861225073687936),
        (60., 1.4769564848042822),
    ] {
        let (s, c) = theta.to_radians().sin_cos();
        let rotation = Matrix3::new(c, -s, 0., s, c, 0., 0., 0., 1.);
        let f = Fixture {
            epsilon: [2.138_f64.powi(2), 2.211_f64.powi(2), 2.211_f64.powi(2)],
            mu: [1.; 3],
            rotation,
            left: [1.444_f64.powi(2), 0.],
            right: [1.444_f64.powi(2), 0.],
        };
        let film = principal_region(
            std::array::from_fn(|i| LinearDispersion::new(f.epsilon[i], 0., 1., 0.)),
            Rotation::from_matrix(std::array::from_fn(|r| {
                std::array::from_fn(|c| rotation[(r, c)])
            }))
            .unwrap(),
        );
        let clad = AnalyticalMaterialHandle::new(LinearDispersion::new(f.left[0], 0., 1., 0.));
        let stack: AnalyticalTensorStack<C> = Stack::builder(clad.clone().into(), clad.into())
            .layer(film, Length::micrometres(0.6))
            .finalise();
        let k = jet(C::from(40536.679401158624));
        let b = k.scale(C::from(neff));
        macro_rules! fields {
            ($backend:expr) => {{
                let evaluator =
                    ComplexPlaneEvaluator::<J, _, _>::compile(&stack, $backend).unwrap();
                let state = evaluator
                    .retain(
                        CanonicalCoordinates::new(k.clone(), b.clone()),
                        f.exterior(&k, &b),
                        Channel::Coupled,
                    )
                    .unwrap();
                let mode = state.workspace().mode().unwrap();
                assert!(
                    mode.residual() < 1e-10,
                    "{theta} {neff}: {}",
                    mode.residual()
                );
                let solution = state.workspace().mode_solution(&mode);
                let mut values = Vec::new();
                for depth in [0., 1e-5, 3e-5, 5e-5, 6e-5] {
                    let fields = solution
                        .fields(
                            crate::StackRegion::Layer(FiniteLayerIndex::new(0)),
                            &jet(C::from(depth)),
                        )
                        .unwrap();
                    values.extend(fields.into_iter().flatten().map(|j| j.value()[()]));
                }
                values
            }};
        }
        let transfer = fields!(Transfer4::new());
        let scatter = fields!(Scatter4::new());
        let gauge = transfer
            .iter()
            .zip(&scatter)
            .map(|(t, s)| t.conj() * s)
            .sum::<C>()
            / transfer.iter().map(|t| t.norm_sqr()).sum::<f64>();
        let scale = scatter.iter().map(|s| s.norm()).fold(0_f64, f64::max);
        for (t, s) in transfer.iter().zip(&scatter) {
            assert!((*s - gauge * t).norm() / scale < 1e-7, "{theta} {neff}");
        }
    }
}
