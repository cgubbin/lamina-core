//! Physical scalar state matching retains small imaginary coordinates.
use lamina_core::{ModeJet1, ScalarAlgebra, ScalarRatioError, SeedJet, propagate_scalar_ratio};
use ndarray::{Ix0, arr0};
use num_complex::Complex64 as C;
type J = ModeJet1<C, Ix0>;
fn constant(z: C) -> J {
    <J as SeedJet>::constant(arr0(z))
}
fn seed(z: C) -> J {
    J::variable(arr0(z), 0).unwrap()
}
fn value(z: &J) -> C {
    z.value()[()]
}
fn step(y: &J, q: &J, f: &J, d: f64) -> J {
    propagate_scalar_ratio(y, q, f, &constant(d.into()), Default::default())
        .unwrap()
        .ratio
}
#[test]
fn homogeneous_waves_propagate_without_changing_their_ratio() {
    for f in [1.0, 2.3] {
        for kappa in [C::new(1.2, 0.0), C::new(0.0, 1.2)] {
            let q = constant(kappa * kappa);
            let factor = constant(f.into());
            for sign in [-1.0, 1.0] {
                let y = constant(sign * C::I * kappa / f);
                let d = if kappa.im > 0.0 { -sign * 0.7 } else { 0.7 };
                let got = step(&y, &q, &factor, d);
                assert!((value(&got) - value(&y)).norm() < 1e-14);
            }
        }
    }
}
#[test]
fn interface_continuous_ratio_obeys_te_tm_and_magnetic_factors() {
    // Independent direct state propagation for E'/mu (TE) or H'/epsilon (TM).
    for f in [1.3, 4.2] {
        for q in [C::new(2.4, 0.0), C::new(-2.4, 0.0)] {
            for d in [-0.3, 0.3] {
                let y = C::new(0.8, 0.12);
                let k = q.sqrt();
                let cos = (k * d).cos();
                let sin = (k * d).sin();
                let expected = (-k * sin / f + cos * y) / (cos + f * sin * y / k);
                let got = step(&constant(y), &constant(q), &constant(f.into()), d);
                assert!((value(&got) - expected).norm() < 1e-13);
            }
        }
    }
}
#[test]
fn propagated_jets_match_independent_refined_differences() {
    let eval = |t: f64| {
        let y = C::new(0.8 + 0.12 * t, 0.03 - 0.01 * t);
        let q = C::new(-2.4 + 0.16 * t, 0.0);
        let f = 1.3 - 0.04 * t;
        let d = 0.3 + 0.02 * t;
        let k = q.sqrt();
        let cos = (k * d).cos();
        let sin = (k * d).sin();
        (-k * sin / f + cos * y) / (cos + f * sin * y / k)
    };
    let along = |v: C, d: C| constant(v).add(&seed(C::ZERO).scale(d));
    let got = propagate_scalar_ratio(
        &along(C::new(0.8, 0.03), C::new(0.12, -0.01)),
        &along((-2.4).into(), 0.16.into()),
        &along(1.3.into(), (-0.04).into()),
        &along(0.3.into(), 0.02.into()),
        Default::default(),
    )
    .unwrap();
    for h in [1e-4, 5e-5] {
        let fd = (eval(h) - eval(-h)) / (2.0 * h);
        assert!((got.ratio.first()[()] - fd).norm() < 1e-8 * fd.norm());
    }
}
fn matching(n: C, t: f64, depth: f64, tm: bool) -> J {
    let k = std::f64::consts::TAU / 1.55e-4;
    let beta = seed(n * k);
    let b2 = beta.square();
    let e0 = 12.115030377941348;
    let e1 = 2.097725277899366;
    let q = |e: f64| constant((e * k * k).into()).subtract(&b2);
    let factor = |e: f64| constant(C::from(if tm { e } else { 1.0 }));
    let kl = q(e0).sqrt();
    let mut kr = q(1.0).sqrt();
    if value(&kr).im < 0.0 {
        kr = kr.negate();
    }
    let left = kl.scale(-C::I).divide(&factor(e0));
    let right = kr.scale(C::I).divide(&factor(1.0));
    let left = step(&left, &q(e1), &factor(e1), t / 0.01);
    let right = step(&right, &q(e1), &factor(e1), -1e-6 / 0.01);
    let left = step(&left, &q(e0), &factor(e0), depth / 0.01);
    let right = step(&right, &q(e0), &factor(e0), -(0.22e-6 - depth) / 0.01);
    left.subtract(&right)
}
#[test]
fn physical_beta_jets_recover_weak_imaginary_values_at_four_matching_depths() {
    let k = std::f64::consts::TAU / 1.55e-4;
    for (t, start, reference) in [
        (
            0.5e-6,
            C::new(2.8528187285040727, 1.8485082489364972e-5),
            1.8485082489423264e-5,
        ),
        (
            1e-6,
            C::new(2.852814833931954, 8.707444033453652e-10),
            8.707444968441698e-10,
        ),
        (
            2e-6,
            C::new(2.852814833748576, 1.501454742709037e-16),
            1.932032514749117e-18,
        ),
        (
            2e-6,
            C::new(2.8528148337485773, 1.3859932677023887e-16),
            1.932032514749117e-18,
        ),
    ] {
        for depth in [0.0, 0.055e-6, 0.165e-6, 0.22e-6] {
            for sign in [-1.0, 1.0] {
                let mut n = sign * start;
                for _ in 0..8 {
                    let f = matching(n, t, depth, false);
                    n -= value(&f) / f.first()[()] / k;
                }
                assert!(
                    (n.im / (sign * reference) - 1.0).abs() < 1e-6,
                    "{t} {depth} {n:?}"
                );
            }
        }
    }
}
#[test]
fn thick_barriers_keep_the_small_component_or_fail_explicitly() {
    let y = constant(C::new(0.4, 0.1));
    let q = constant((-1.0).into());
    let f = constant(1.0.into());
    let got = step(&y, &q, &f, 100.0);
    // Exact imaginary part of a real-coefficient Mobius transform.
    let r = (C::ONE - value(&y)) / (C::ONE + value(&y));
    let p = (-200.0_f64).exp();
    let expected = -2.0 * r.im * p / (C::ONE + r * p).norm_sqr();
    assert!((value(&got).im / expected - 1.0).abs() < 1e-14);
    assert_eq!(
        propagate_scalar_ratio(&y, &q, &f, &constant(400.0.into()), Default::default())
            .unwrap_err(),
        ScalarRatioError::AttenuationUnderflow
    );
    assert_eq!(
        propagate_scalar_ratio(
            &constant((-1.0).into()),
            &q,
            &f,
            &constant(1.0.into()),
            Default::default()
        )
        .unwrap_err(),
        ScalarRatioError::SingularChart
    );
    assert_eq!(
        propagate_scalar_ratio(
            &y,
            &q,
            &constant(C::ZERO),
            &constant(1.0.into()),
            Default::default()
        )
        .unwrap_err(),
        ScalarRatioError::InvalidInput
    );
}
