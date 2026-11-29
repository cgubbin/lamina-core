//! The matrix exponential of a jet-valued matrix by scaling and squaring.
//!
//! `exp(A) = (exp(A / 2^s))^(2^s)` with `exp(A / 2^s)` from its Taylor
//! series. The exponent `s` is chosen once from the values of every sample, so
//! the same arithmetic is applied to every derivative component: the result is
//! entire in the entries of `A`, with no eigenvalues, and so holds at
//! degenerate and defective matrices alike in exact arithmetic. Finite
//! precision can lose accuracy under strong nonnormality. Derivative
//! intermediates can overflow even when the final mathematical rate is finite.
//! Checked characteristic evaluation inspects every component of the returned
//! characteristic jet.

use crate::algebra::EntryAlgebra;

use super::matrix::Matrix;

/// Taylor degree of the scaled kernel; with `‖A / 2^s‖ ≤ 1/2` the truncation
/// error is below `2⁻¹⁷ / 17! ≈ 2·10⁻²⁰`.
const TAYLOR_DEGREE: u32 = 16;

/// Work bound for scaling finite inputs. This does not establish that every
/// exponential or derivative within the bound is representable.
const MAX_SQUARINGS: u32 = 1100;

/// `exp(A)` of a square matrix.
pub(crate) fn exponential<A: EntryAlgebra>(matrix: &Matrix<A>) -> Matrix<A> {
    let norm = matrix.value_norm();
    let squarings = if norm.is_finite() && norm > 0.5 {
        ((norm / 0.5).log2().ceil() as u32).min(MAX_SQUARINGS)
    } else {
        0
    };
    let like = matrix.get(0, 0);
    let half: A::Scalar = nalgebra::convert(0.5);
    let scaled = (0..squarings).fold(matrix.clone(), |scaled, _| scaled.scale(half));

    // Horner form of Σ_k X^k / k!: I + X (I + X/2 (I + X/3 (…))).
    let identity = Matrix::identity(matrix.rows(), like);
    let mut result = identity.clone();
    for k in (1..=TAYLOR_DEGREE).rev() {
        let reciprocal: A::Scalar = nalgebra::convert(1.0 / f64::from(k));
        result = identity.add(&scaled.multiply(&result).scale(reciprocal));
    }

    (0..squarings).fold(result, |result, _| result.multiply(&result))
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use ndarray::{Ix0, arr0};
    use num_complex::Complex64 as C;

    use super::*;
    use crate::algebra::{ArrayJet0, ArrayJet1, RealParameter, ScalarAlgebra, SeedJet};

    type J0 = ArrayJet0<C, Ix0, RealParameter>;
    type J1 = ArrayJet1<C, Ix0, RealParameter>;

    fn constant(rows: &[&[C]]) -> Matrix<J0> {
        Matrix::from_fn(rows.len(), rows[0].len(), |row, column| {
            J0::lift_constant(arr0(rows[row][column]))
        })
    }

    fn value(matrix: &Matrix<J0>, row: usize, column: usize) -> C {
        matrix.get(row, column).value()[()]
    }

    #[test]
    fn diagonalisable_matrix_matches_its_eigen_decomposition() {
        // A = V diag(λ) V⁻¹ with V = [[1, 1], [1, −1]] / √2 symmetric.
        let (a, b) = (C::new(0.3, 1.7), C::new(-2.1, 0.4));
        let half = C::new(0.5, 0.0);
        let matrix = constant(&[
            &[(a + b) * half, (a - b) * half],
            &[(a - b) * half, (a + b) * half],
        ]);
        let result = exponential(&matrix.scale(C::new(0.0, 3.0)));
        let (ea, eb) = ((a * C::new(0.0, 3.0)).exp(), (b * C::new(0.0, 3.0)).exp());

        for (row, column, expected) in [
            (0, 0, (ea + eb) * half),
            (0, 1, (ea - eb) * half),
            (1, 1, (ea + eb) * half),
        ] {
            let actual = value(&result, row, column);
            assert_relative_eq!(
                actual.re,
                expected.re,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
            assert_relative_eq!(
                actual.im,
                expected.im,
                epsilon = 1e-12,
                max_relative = 1e-12
            );
        }
    }

    #[test]
    fn defective_matrix_gives_the_jordan_exponential() {
        // exp([[λ, 1], [0, λ]] t) = e^{λt} [[1, t], [0, 1]], with t large.
        let lambda = C::new(-0.2, 1.1);
        let t = C::new(40.0, 0.0);
        let matrix = constant(&[&[lambda * t, t], &[C::new(0.0, 0.0), lambda * t]]);
        let result = exponential(&matrix);
        let e = (lambda * t).exp();

        for (row, column, expected) in [(0, 0, e), (0, 1, e * t), (1, 0, C::new(0.0, 0.0))] {
            let actual = value(&result, row, column);
            assert!((actual - expected).norm() <= 1e-12 * (1.0 + expected.norm()));
        }
    }

    #[test]
    fn derivatives_are_continuous_through_a_degenerate_matrix() {
        // exp(t A(p)) with A(p) = [[0, 1], [p, 0]]: eigenvalues ±√p meet at p = 0.
        // d/dp exp(tA) at p has the closed form of the entire series in p.
        let t = 2.5;
        let derivative_at = |p: f64| {
            let parameter = <J1 as SeedJet>::variable(arr0(C::new(p, 0.0)), 0).unwrap();
            let one = ScalarAlgebra::one_like(&parameter);
            let zero = ScalarAlgebra::zero_like(&parameter);
            let matrix = Matrix::from_fn(2, 2, |row, column| match (row, column) {
                (0, 1) => one.clone(),
                (1, 0) => parameter.clone(),
                _ => zero.clone(),
            })
            .scale(C::new(t, 0.0));
            exponential(&matrix).get(0, 0).clone()
        };
        // cosh(t√p) = Σ (t²p)^k / (2k)!; d/dp at 0 = t²/2.
        let at_zero = derivative_at(0.0);
        let expected = t * t / 2.0;
        assert!((at_zero.first()[()] - C::new(expected, 0.0)).norm() < 1e-12);

        for p in [1e-6, -1e-6] {
            let nearby = derivative_at(p);
            assert!((nearby.first()[()] - at_zero.first()[()]).norm() < 1e-4);
        }
    }
}

#[cfg(test)]
mod support_audit {
    use super::*;
    use crate::test_support::jet::HoloJ2;
    use ndarray::arr0;
    use num_complex::Complex64 as C;

    #[test]
    fn nonnormal_exponential_value_and_two_rates_have_independent_references() {
        // A(p) = lambda I + [[0,s],[p,0]]. At p=0 the nilpotent
        // expansion gives all three reference matrices without an eigensolve
        // or the production matrix exponential.
        for lambda in [-0.2_f64, -10.0, -100.0, -700.0] {
            for shear in [1.0_f64, 1e2, 1e4, 1e6, 1e10, 1e12] {
                let constant = |v| HoloJ2::constant(arr0(C::from(v)));
                let a = Matrix::from_fn(2, 2, |row, column| match (row, column) {
                    (0, 0) | (1, 1) => constant(lambda),
                    (0, 1) => constant(shear),
                    _ => HoloJ2::from_parts(
                        arr0(C::from(0.0)),
                        arr0(C::from(1.0)),
                        arr0(C::from(0.0)),
                    ),
                });
                let result = exponential(&a);
                let expected = [
                    [[1.0, shear], [0.0, 1.0]],
                    [[shear / 2.0, shear * shear / 6.0], [1.0, shear / 2.0]],
                    [
                        [shear * shear / 12.0, shear.powi(3) / 60.0],
                        [shear / 3.0, shear * shear / 12.0],
                    ],
                ];
                let mut error = [0.0_f64; 3];
                let mut scale = [0.0_f64; 3];
                // Keep row/column indexing aligned across the three analytic jet matrices.
                #[allow(clippy::needless_range_loop)]
                for row in 0..2 {
                    for column in 0..2 {
                        let jet = result.get(row, column);
                        let actual = [jet.value()[()], jet.first()[()], jet.second()[()]];
                        for order in 0..3 {
                            let reference = lambda.exp() * expected[order][row][column];
                            error[order] = error[order].max((actual[order] - reference).norm());
                            scale[order] = scale[order].max(reference.abs());
                        }
                    }
                }
                let relative = std::array::from_fn::<_, 3, _>(|order| error[order] / scale[order]);
                eprintln!("lambda={lambda} shear={shear:e} errors={relative:?}");
                if shear <= 1e4 {
                    assert!(
                        relative.iter().all(|e| e.is_finite() && *e < 1e-8),
                        "{relative:?}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod derivative_range_audit {
    use super::*;
    use crate::test_support::jet::HoloJ2;
    use ndarray::arr0;
    use num_complex::Complex64 as C;

    #[test]
    fn finite_value_and_first_rate_do_not_guarantee_a_representable_second_rate() {
        // exp(-700 + 1e180 p) at p=0 has finite value and two finite
        // mathematical rates. The intermediate squared rate overflows f64
        // before the large damping factor can reduce it.
        let a = Matrix::from_fn(1, 1, |_, _| {
            HoloJ2::from_parts(
                arr0(C::from(-700.0)),
                arr0(C::from(1e180)),
                arr0(C::from(0.0)),
            )
        });
        let result = exponential(&a);
        let jet = result.get(0, 0);
        assert!(jet.value()[()].re.is_finite());
        assert!(jet.first()[()].re.is_finite());
        assert!((jet.value()[()].re / (-700.0_f64).exp() - 1.0).abs() < 1e-8);
        let exact_first = (1e180_f64.ln() - 700.0).exp();
        assert!((jet.first()[()].re / exact_first - 1.0).abs() < 1e-8);
        let exact_second = (2.0_f64 * 1e180_f64.ln() - 700.0).exp();
        assert!(exact_second.is_finite() && exact_second > 0.0);
        assert!(!jet.second()[()].norm().is_finite());
    }
}
