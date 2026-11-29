//! Value-only continuity reference and diagnostics for the characteristic.

use nalgebra::DMatrix;
use ndarray::arr0;
use num_complex::Complex64 as C;

use super::*;
use crate::{
    AnalyticalMaterialHandle, AnalyticalTensorStack, ComplexPlane, ComplexPlaneEvaluator,
    ExteriorBranch, IncidentSide, ProjectJonesAmplitudes, Rotation, Stack, Transfer4,
    test_support::{
        jet::{HoloJ0, HoloJ2},
        materials::{ComplexQuadratic, principal_region},
    },
};
use lamina_units::Length;

struct LayerTraces {
    forward_left: DMatrix<C>,
    forward_right: DMatrix<C>,
    backward_left: DMatrix<C>,
    backward_right: DMatrix<C>,
}

/// Unknowns are the left exterior amplitude, each layer's forward amplitude
/// at its left edge and backward amplitude at its right edge, then the right
/// exterior amplitude. A dense LU is independent of the production sweep.
fn interface_system(left: &DMatrix<C>, layers: &[LayerTraces], right: &DMatrix<C>) -> DMatrix<C> {
    let m = left.ncols();
    let n = 2 * m;
    let size = n * (layers.len() + 1);
    let mut system = DMatrix::zeros(size, size);
    system.view_mut((0, 0), (n, m)).copy_from(left);
    system
        .view_mut((size - n, size - m), (n, m))
        .copy_from(&(-right));
    for (index, layer) in layers.iter().enumerate() {
        let row = index * n;
        let forward = m + row;
        let backward = forward + m;
        system
            .view_mut((row, forward), (n, m))
            .copy_from(&(-&layer.forward_left));
        system
            .view_mut((row, backward), (n, m))
            .copy_from(&(-&layer.backward_left));
        system
            .view_mut((row + n, forward), (n, m))
            .copy_from(&layer.forward_right);
        system
            .view_mut((row + n, backward), (n, m))
            .copy_from(&layer.backward_right);
    }
    system
}

fn column(values: &[f64]) -> DMatrix<C> {
    DMatrix::from_fn(values.len(), 1, |row, _| values[row].into())
}

#[test]
fn full_interface_system_survives_a_singular_intermediate_block() {
    let forward = column(&[1.0, 0.0]);
    let backward = column(&[0.0, 1.0]);
    let layer = LayerTraces {
        forward_left: forward.clone(),
        forward_right: forward.clone(),
        backward_left: backward.clone(),
        backward_right: backward.clone(),
    };
    for t in [-1e-2, 0.0, 1e-2] {
        let left = column(&[1.0, t]);
        let system = interface_system(&left, std::slice::from_ref(&layer), &backward);
        let pivot = system.view((0, 0), (2, 2)).into_owned().determinant();
        assert_eq!(pivot, C::from(t));
        assert_eq!(system.determinant(), C::from(-1.0));
    }
}

#[test]
fn projected_column_and_restricted_row_rank_are_distinct() {
    let e1 = column(&[1.0, 0.0]);
    let e2 = column(&[0.0, 1.0]);
    let projector = &e2 * e2.transpose();
    assert_eq!(projector.trace(), C::from(1.0));
    assert_eq!(&projector * &e1, column(&[0.0, 0.0]));

    for t in [-1e-2, 0.0, 1e-2] {
        let u = column(&[t, 1.0]);
        let v = column(&[1.0, 1.0 - t]);
        let projector = &u * v.transpose();
        assert_eq!(&projector * &e1, u);
        assert_eq!(projector[(0, 0)], C::from(t));
        assert!((&projector * &projector - projector).norm() < 1e-14);
    }
}

fn constant(epsilon: C) -> ComplexQuadratic {
    ComplexQuadratic {
        epsilon: [epsilon, C::default(), C::default()],
        mu: [C::from(1.0), C::default(), C::default()],
    }
}

type Checked<E> = Result<C, crate::DeterminantEvaluationError<E>>;

struct Probe {
    reference: C,
    scatter: Checked<Scatter4Error>,
    transfer: Checked<crate::Transfer4Error>,
    raw_scatter: C,
    first_pivot_margin: f64,
    restricted_row_margin: f64,
    exterior_margin: f64,
    driven_finite: bool,
}

fn refused_first_pivot(result: &Checked<Scatter4Error>) -> bool {
    matches!(
        result,
        Err(crate::DeterminantEvaluationError::Backend {
            source: Scatter4Error::IllConditionedPivot { layer }
        }) if *layer == FiniteLayerIndex::new(0)
    )
}

fn values<A: EntryAlgebra<Scalar = C>>(matrix: &Matrix<A>) -> DMatrix<C> {
    sample_matrices(matrix).pop().unwrap()
}

fn margin(matrix: DMatrix<C>) -> f64 {
    let singular = matrix.svd(false, false).singular_values;
    singular.min() / singular.max()
}

/// Boundary coordinates and the layer generator come from core. The two
/// layer propagations and global continuity determinant use dense value-only
/// linear algebra, independent of the restricted-row and sweep solves.
fn compare_layer_systems(stack: &AnalyticalTensorStack<C>, k0: f64, beta: C, anchor: C) -> Probe {
    let channel = Channel::Coupled;
    let jet = |x: C| HoloJ0::constant(arr0(x));
    let coordinates = CanonicalCoordinates::new(jet(k0.into()), jet(beta));
    let wave = jet(C::i() * (beta * beta - k0 * k0).sqrt());
    let branch = ExteriorBranch::Pair([wave.clone(), wave]);
    let exterior = ExteriorWavevectors::from_branches(Some(branch.clone()), Some(branch));
    let scatter = Scatter4::continued_from(C::from(k0), anchor);
    let evaluator = ComplexPlaneEvaluator::<HoloJ0, _, _>::compile(stack, scatter).unwrap();
    let transfer = ComplexPlaneEvaluator::<HoloJ0, _, _>::compile(stack, Transfer4::new())
        .unwrap()
        .checked_determinant(&coordinates, &exterior, channel)
        .map(|d| d.value()[()]);

    let mut reference = C::default();
    let mut first_pivot_margin = f64::NAN;
    let mut restricted_row_margin = 1.0_f64;
    let mut exterior_margin = f64::NAN;
    let roots = continued_roots::<HoloJ0, ComplexPlane, _>(
        [k0.into(), anchor],
        &coordinates,
        evaluator.stack(),
        channel,
    )
    .unwrap();
    accumulate::<HoloJ0, ComplexPlane, _, Scatter4Error>(
        &coordinates,
        evaluator.stack(),
        &exterior,
        channel,
        RunMode::ResponseOnly,
        |context, layers, _| {
            let left = &context.boundary(StackSide::Left).outgoing;
            let right = &context.boundary(StackSide::Right).outgoing;
            let mut traces = Vec::new();
            let references = reference_positions(channel);
            for ((region, thickness), roots) in layers.iter().zip(&roots) {
                let split = Split::from_ordered(&region.generator, roots).unwrap();
                let generator = &region.generator;
                let columns =
                    Matrix::unit_columns(generator.rows(), &references, generator.get(0, 0));
                let forward = split.projector.multiply(&columns);
                let backward = columns.subtract(&forward);
                let forward_left = values(&forward);
                let backward_right = values(&backward);
                for basis in [&forward, &backward] {
                    let rows = basis.select(&references, &[0, 1]);
                    restricted_row_margin = restricted_row_margin.min(margin(values(&rows)));
                }
                let generator = values(generator);

                // Pick an orthonormal directional basis with a value-only SVD.
                // This avoids using the production projected reference rows.
                let phase = |basis: &DMatrix<C>, signed_thickness: C| {
                    let svd = basis.clone().svd(true, false);
                    let span = svd.u.unwrap();
                    let projected = span.adjoint() * &generator * &span;
                    &span * (projected * signed_thickness).exp() * (span.adjoint() * basis)
                };
                let distance =
                    C::i() * values(&Matrix::from_fn(1, 1, |_, _| thickness.clone()))[(0, 0)];
                traces.push(LayerTraces {
                    forward_right: phase(&forward_left, distance),
                    backward_left: phase(&backward_right, -distance),
                    forward_left,
                    backward_right,
                });
            }
            let left = &sample_matrices(left)[0];
            let right = &sample_matrices(right)[0];
            exterior_margin = margin(left.clone()).min(margin(right.clone()));
            let system = interface_system(left, &traces, right);
            first_pivot_margin = margin(system.view((0, 0), (4, 4)).into_owned());
            reference = system.determinant();
            // The containing backend helper only supplies the same physical
            // inputs. Its return value is unused by the reference.
            let like = context.boundary(StackSide::Left).outgoing.get(0, 0);
            Ok(Solved {
                characteristic: like.zero_like(),
                left: Matrix::zeros(2, 4, like),
                right: Matrix::zeros(2, 4, like),
                states: None,
            })
        },
    )
    .unwrap();

    let scatter = evaluator
        .checked_determinant(&coordinates, &exterior, channel)
        .map(|d| d.value()[()]);
    let response = evaluator.solve(&coordinates, &exterior, channel).unwrap();
    let raw_scatter = response.determinant().value().value()[()];
    let driven_finite = {
        let jones = response
            .entries()
            .project_jones_amplitudes(response.context(), IncidentSide::Left);
        (0..2).all(|row| {
            (0..2).all(|column| {
                [
                    jones.reflection(row, column),
                    jones.transmission(row, column),
                ]
                .into_iter()
                .all(|entry| entry.is_some_and(|value| value.value()[()].norm().is_finite()))
            })
        })
    };
    Probe {
        reference,
        scatter,
        transfer,
        raw_scatter,
        first_pivot_margin,
        restricted_row_margin,
        exterior_margin,
        driven_finite,
    }
}

#[test]
fn bounded_reference_matches_the_sweep_on_a_rotated_absorbing_layer() {
    let clad = AnalyticalMaterialHandle::new(constant(C::from(1.0)));
    for thickness in [0.15, 1.0, 400.0] {
        for angle in [0.2, 0.5, 0.8] {
            let principal = [4.0, 4.4, 3.6].map(|epsilon| constant(C::new(epsilon, 0.35)));
            let stack = Stack::builder(clad.clone().into(), clad.clone().into())
                .layer(
                    principal_region(principal, Rotation::from_euler(angle, 0.6, 0.3)),
                    Length::centimetres(thickness),
                )
                .finalise();
            for beta in [C::new(5.5, 0.2), C::new(6.0, 0.1), C::new(9.0, 0.2)] {
                let p = compare_layer_systems(&stack, 4.0, beta, beta);
                let scatter = p.scatter.unwrap();
                assert!(
                    (scatter - p.reference).norm() <= 1e-9 * p.reference.norm().max(1.0),
                    "d={thickness}, beta={beta}, reference={}, scatter={scatter}",
                    p.reference
                );
                assert!(p.exterior_margin > 1e-3 && p.restricted_row_margin > 1e-3);
                assert!(p.first_pivot_margin > 1e-3 && p.driven_finite);
                if thickness < 2.0 {
                    assert!(p.transfer.unwrap().norm().is_finite());
                } else if beta.re > 8.0 {
                    assert!(p.transfer.is_err(), "d={thickness}, beta={beta}");
                }
            }
        }
    }
}

#[test]
fn finite_metal_film_at_the_single_interface_plasmon_wavenumber() {
    let clad = AnalyticalMaterialHandle::new(constant(C::from(1.0)));
    let metal = AnalyticalMaterialHandle::new(constant(C::from(-25.0 / 16.0)));
    let stack = Stack::builder(clad.clone().into(), clad.into())
        .layer(metal.into(), Length::centimetres(0.3))
        .finalise();
    // At k0=3 and beta=5 the two decay constants are 4 and 25/4.
    // The first vacuum/metal interface alone supports a TM surface wave:
    // 4/epsilon_vacuum + (25/4)/epsilon_metal = 0.
    // A finite metal film couples its two interfaces and moves the roots.
    let centre = C::from(5.0);
    for offset in [1e-4, 1e-8, 1e-12, 0.0, -1e-12, -1e-8, -1e-4] {
        let p = compare_layer_systems(&stack, 3.0, centre + offset, centre);
        eprintln!(
            "offset={offset:e} first={:e} ref={} scatter={:?} transfer={:?} driven={}",
            p.first_pivot_margin, p.reference, p.scatter, p.transfer, p.driven_finite
        );
        assert!(p.reference.norm() > 1e-4);
        assert!(p.transfer.unwrap().norm() > 1e-4);
        assert!(p.restricted_row_margin > 1e-3 && p.exterior_margin > 1e-3);
        if offset.abs() < 1e-7 {
            assert!(refused_first_pivot(&p.scatter), "{:?}", p.scatter);
        } else {
            assert!((p.scatter.unwrap() - p.reference).norm() < 1e-10);
        }
        if offset == 0.0 {
            assert!(p.first_pivot_margin < 1e-14);
            assert!(p.raw_scatter.norm().is_finite() && p.driven_finite);
        }
    }
}

fn winding(samples: &[C]) -> f64 {
    samples
        .windows(2)
        .map(|pair| (pair[1] / pair[0]).arg())
        .sum::<f64>()
        / std::f64::consts::TAU
}

#[test]
fn an_exact_single_interface_surface_pole_has_finite_characteristics() {
    let k0 = 3.0;
    let epsilon = -25.0 / 16.0;
    let clad = AnalyticalMaterialHandle::new(constant(C::from(1.0)));
    let metal = AnalyticalMaterialHandle::new(constant(C::from(epsilon)));
    let stack: AnalyticalTensorStack<C> = Stack::builder(clad.into(), metal.into()).finalise();
    let centre = C::from(5.0);
    let scatter = ComplexPlaneEvaluator::<HoloJ0, _, _>::compile(
        &stack,
        Scatter4::continued_from(k0.into(), centre),
    )
    .unwrap();
    let transfer =
        ComplexPlaneEvaluator::<HoloJ0, _, _>::compile(&stack, Transfer4::new()).unwrap();
    let evaluate = |beta: C| {
        let decay = |eps| (beta * beta - C::from(k0 * k0 * eps)).sqrt();
        let branch = |eps| {
            let wave = HoloJ0::constant(arr0(C::i() * decay(eps)));
            ExteriorBranch::Pair([wave.clone(), wave])
        };
        let coordinates = CanonicalCoordinates::new(
            HoloJ0::constant(arr0(k0.into())),
            HoloJ0::constant(arr0(beta)),
        );
        let exterior = ExteriorWavevectors::from_branches(Some(branch(1.0)), Some(branch(epsilon)));
        let channel = Channel::Coupled;
        [
            decay(1.0) + decay(epsilon) / epsilon,
            scatter
                .checked_determinant(&coordinates, &exterior, channel)
                .unwrap()
                .value()[()],
            transfer
                .checked_determinant(&coordinates, &exterior, channel)
                .unwrap()
                .value()[()],
        ]
    };

    // The analytic interface equation vanishes exactly in binary arithmetic.
    // The production projector and determinants are still subject to roundoff.
    let at_pole = evaluate(centre);
    assert_eq!(at_pole[0], C::default());
    assert!(at_pole[1..].iter().all(|d| d.norm() < 1e-12));
    for radius in [1e-2, 1e-4, 1e-6] {
        let on_circle: Vec<_> = (0..=64)
            .map(|step| {
                let angle = std::f64::consts::TAU * f64::from(step) / 64.0;
                evaluate(centre + C::from_polar(radius, angle))
            })
            .collect();
        for index in 0..3 {
            let characteristic: Vec<_> = on_circle.iter().map(|sample| sample[index]).collect();
            assert!((winding(&characteristic) - 1.0).abs() < 1e-10);
        }
    }
}

#[test]
fn the_intermediate_pivot_limitation_persists_under_tensor_rotation() {
    let clad = AnalyticalMaterialHandle::new(constant(C::from(1.0)));
    let epsilon = -25.0 / 16.0;
    let centre = C::from(5.0);
    for angle in [0.2, 0.5, 0.8] {
        let metal = principal_region(
            [epsilon - 0.02, epsilon, epsilon + 0.02].map(|e| constant(e.into())),
            Rotation::from_euler(angle, 0.6, 0.3),
        );
        let stack = Stack::builder(clad.clone().into(), clad.clone().into())
            .layer(metal, Length::centimetres(0.3))
            .finalise();
        let evaluate = |beta| compare_layer_systems(&stack, 3.0, C::from(beta), centre);
        // The isotropic limit supplies the search interval. Minimise the
        // first-block SVD margin independently of the characteristic.
        let (mut lo, mut hi) = (4.9, 5.1);
        for _ in 0..64 {
            let a = (2.0 * lo + hi) / 3.0;
            let b = (lo + 2.0 * hi) / 3.0;
            if evaluate(a).first_pivot_margin < evaluate(b).first_pivot_margin {
                hi = b;
            } else {
                lo = a;
            }
        }
        let beta = (lo + hi) * 0.5;
        assert!((4.91..5.09).contains(&beta), "angle={angle}, beta={beta}");
        for offset in [-1e-5, 0.0, 1e-5] {
            let p = evaluate(beta + offset);
            let relative_error = p
                .scatter
                .as_ref()
                .ok()
                .map(|value| (value - p.reference).norm() / p.reference.norm());
            eprintln!(
                "angle={angle} beta={:.15} offset={offset:e} first={:.3e} rows={:.3e} exterior={:.3e} relative_error={relative_error:?} driven_finite={}",
                beta + offset,
                p.first_pivot_margin,
                p.restricted_row_margin,
                p.exterior_margin,
                p.driven_finite,
            );
            assert!(p.reference.norm() > 1e-3 && p.transfer.unwrap().norm() > 1e-2);
            assert!(p.restricted_row_margin > 1e-3 && p.exterior_margin > 1e-3);
            if offset == 0.0 {
                assert!(p.first_pivot_margin < 1e-13);
                assert!(refused_first_pivot(&p.scatter));
            } else {
                assert!(p.first_pivot_margin > 1e-8);
                assert!(relative_error.unwrap() < 1e-7 && p.driven_finite);
            }
        }
    }
}

#[test]
fn winding_around_the_removable_film_pivot() {
    let clad = AnalyticalMaterialHandle::new(constant(C::from(1.0)));
    let metal = AnalyticalMaterialHandle::new(constant(C::from(-25.0 / 16.0)));
    let centre = C::from(5.0);
    for thickness in [0.3, 1.0, 2.0] {
        let stack = Stack::builder(clad.clone().into(), clad.clone().into())
            .layer(metal.clone().into(), Length::centimetres(thickness))
            .finalise();
        for radius in [1e-6, 1e-10, 1e-13] {
            let mut reference = Vec::new();
            let mut scatter = Vec::new();
            let mut transfer = Vec::new();
            let mut max_relative_error = 0.0_f64;
            for step in 0..=64 {
                let angle = std::f64::consts::TAU * f64::from(step) / 64.0;
                let beta = centre + C::from_polar(radius, angle);
                let p = compare_layer_systems(&stack, 3.0, beta, centre);
                reference.push(p.reference);
                transfer.push(p.transfer.unwrap());
                if let Ok(value) = p.scatter {
                    max_relative_error =
                        max_relative_error.max((value - p.reference).norm() / p.reference.norm());
                    scatter.push(value);
                } else {
                    assert!(refused_first_pivot(&p.scatter), "{:?}", p.scatter);
                }
            }
            let count = (scatter.len() == reference.len()).then(|| winding(&scatter));
            eprintln!(
                "thickness={thickness} radius={radius:e} reference={:.3e} transfer={:.3e} scatter={count:?} max_relative_error={max_relative_error:.3e}",
                winding(&reference),
                winding(&transfer),
            );
            assert!(winding(&reference).abs() < 1e-10);
            assert!(winding(&transfer).abs() < 1e-10);
            if radius >= 1e-6 {
                assert!(count.unwrap().abs() < 1e-10);
            } else {
                assert!(
                    scatter.is_empty(),
                    "no sample on the small contour is usable"
                );
            }
        }
    }
}

#[test]
fn checked_characteristic_preserves_derivative_jets_away_from_the_refused_pivot() {
    let clad = AnalyticalMaterialHandle::new(constant(C::from(1.0)));
    let metal = AnalyticalMaterialHandle::new(constant(C::from(-25.0 / 16.0)));
    let stack = Stack::builder(clad.clone().into(), clad.into())
        .layer(metal.into(), Length::centimetres(0.3))
        .finalise();
    let evaluator = ComplexPlaneEvaluator::<HoloJ2, _, _>::compile(
        &stack,
        Scatter4::continued_from(C::from(3.0), C::from(5.0)),
    )
    .unwrap();
    let evaluate = |beta: f64| {
        let q = (beta * beta - 9.0).sqrt();
        let wave = HoloJ2::from_parts(
            arr0(C::i() * q),
            arr0(C::i() * (beta / q)),
            arr0(-C::i() * (9.0 / q.powi(3))),
        );
        let pair = ExteriorBranch::Pair([wave.clone(), wave]);
        let exterior = ExteriorWavevectors::from_branches(Some(pair.clone()), Some(pair));
        let coords = CanonicalCoordinates::new(
            HoloJ2::constant(arr0(C::from(3.0))),
            HoloJ2::from_parts(arr0(beta.into()), arr0(C::from(1.0)), arr0(C::default())),
        );
        evaluator.checked_determinant(&coords, &exterior, Channel::Coupled)
    };

    for beta in [5.0 - 1e-8, 5.0, 5.0 + 1e-8] {
        assert!(matches!(
            evaluate(beta),
            Err(crate::DeterminantEvaluationError::Backend {
                source: Scatter4Error::IllConditionedPivot { .. }
            })
        ));
    }
    let beta = 5.01;
    let result = evaluate(beta).unwrap();
    let f = |beta: f64| compare_layer_systems(&stack, 3.0, beta.into(), 5.0.into()).reference;
    let h = 1e-3;
    let [lo2, lo, value, hi, hi2] = [-2.0, -1.0, 0.0, 1.0, 2.0].map(|j| f(beta + j * h));
    let first = (lo2 - 8.0 * lo + 8.0 * hi - hi2) / (12.0 * h);
    let second = (-lo2 + 16.0 * lo - 30.0 * value + 16.0 * hi - hi2) / (12.0 * h * h);
    assert!((result.value().value()[()] - value).norm() < 1e-12);
    assert!((result.value().first()[()] - first).norm() < 1e-8);
    assert!((result.value().second()[()] - second).norm() < 1e-7);
}

#[test]
fn absorption_and_thickness_support_is_recorded_for_all_four_backends() {
    use crate::{Polarisation, Scatter2, Transfer2};
    for loss in [0.0, 0.1, 1.0, 10.0] {
        for thickness in [0.1, 10.0, 1000.0] {
            let stack =
                Stack::from_analytical_materials(constant(C::from(1.0)), constant(C::from(1.0)))
                    .analytical_layer(constant(C::new(4.0, loss)), Length::centimetres(thickness))
                    .finalise();
            let k0 = 3.0;
            let beta = 0.4;
            let jet = |v: C| HoloJ0::constant(arr0(v));
            let coords = CanonicalCoordinates::new(jet(k0.into()), jet(beta.into()));
            let wave = jet(C::from(k0 * k0 - beta * beta).sqrt());
            let scalar = ExteriorWavevectors::new(wave.clone(), wave.clone());
            let pair = ExteriorBranch::Pair([wave.clone(), wave]);
            let coupled = ExteriorWavevectors::from_branches(Some(pair.clone()), Some(pair));
            macro_rules! result {
                ($backend:expr,$ext:expr,$channel:expr) => {
                    ComplexPlaneEvaluator::<HoloJ0, _, _>::compile(&stack, $backend)
                        .unwrap()
                        .checked_determinant(&coords, $ext, $channel)
                        .map(|d| d.value()[()])
                };
            }
            let t2 = result!(Transfer2::new(), &scalar, Polarisation::TransverseElectric);
            let s2 = result!(Scatter2::new(), &scalar, Polarisation::TransverseElectric);
            let t4 = result!(Transfer4::new(), &coupled, Channel::Coupled);
            let s4 = result!(Scatter4::new(), &coupled, Channel::Coupled);
            eprintln!("loss={loss} d={thickness} T2={t2:?} S2={s2:?} T4={t4:?} S4={s4:?}");
            assert!(s4.is_ok());
            let driven = ComplexPlaneEvaluator::<HoloJ0, _, _>::compile(&stack, Scatter2::new())
                .unwrap()
                .solve(&coords, &scalar, Polarisation::TransverseElectric)
                .unwrap();
            let amplitudes: crate::PlaneWaveAmplitudes<HoloJ0> =
                driven.amplitudes(crate::IncidentSide::Left);
            let (r, t) = amplitudes.into_parts();
            assert!(r.value()[()].norm().is_finite() && t.value()[()].norm().is_finite());
            if thickness < 1000.0 || loss < 1.0 {
                assert!(s2.is_ok());
            } else {
                assert!(matches!(
                    s2,
                    Err(crate::DeterminantEvaluationError::NonFiniteOutput)
                ));
            }
            if thickness == 0.1 {
                assert!(t2.is_ok() && t4.is_ok());
            }
            if thickness == 1000.0 && loss >= 1.0 {
                assert!(t2.is_err() && t4.is_err());
            }
        }
    }
}
