//! Value response to a prescribed tangential jump on an existing analytic sheet.
use super::{
    CoupledWorkspace,
    matrix::{Matrix, sample_matrices},
    pole::{CoupledPoleError, CoupledPolePoint, basis_at, matching},
};
use crate::{ModeJet1, ScalarAlgebra};
use nalgebra::DMatrix;
use ndarray::Ix0;
use num_complex::Complex64 as C;
type J = ModeJet1<C, Ix0>;

/// Owned off-pole state response to `t(z_s+) - t(z_s-) = jump`.
///
/// The state order is `(Ex, Z0 Hy, Ey, -Z0 Hx)`. All four state/jump entries
/// have the same field units chosen by the caller; this is not an electric
/// current-moment or electric Green dyad interface. Coordinates use core's cm
/// and cm^-1 convention. No derivative, pole count or residue is returned.
#[derive(Clone, Debug)]
pub struct CoupledSourceJumpResponse {
    pub source: CoupledPolePoint,
    pub observer: CoupledPolePoint,
    pub k0_per_cm: C,
    pub beta_per_cm: C,
    pub jump: [C; 4],
    pub tangential_state: [C; 4],
    /// sigma_min / sigma_max of the source-plane matching matrix.
    /// This diagnoses this representation, not physical pole multiplicity.
    pub relative_matching_margin: f64,
}

/// Numerical unavailability, separate from physical feasibility or modal order.
#[derive(Clone, Debug, thiserror::Error)]
pub enum CoupledSourceJumpError {
    #[error("nonfinite source jump or spectral coordinate")]
    NonFiniteInput,
    #[error("coincident source/observation points require a separate trace contract")]
    CoincidentPoints,
    #[error("analytic source/observation bases unavailable: {0}")]
    AnalyticBasis(#[from] CoupledPoleError),
    #[error("no usable source matching singular-value decomposition")]
    MatchingDecomposition,
    #[error("source matching unresolved: relative margin {relative_margin:e}")]
    UnresolvedMatching { relative_margin: f64 },
    #[error("nonfinite source response")]
    NonFiniteOutput,
}

impl CoupledWorkspace<J> {
    pub(crate) fn source_jump_response(
        &self,
        source: CoupledPolePoint,
        observer: CoupledPolePoint,
        jump: [C; 4],
    ) -> Result<([C; 4], f64), CoupledSourceJumpError> {
        if !jump.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(CoupledSourceJumpError::NonFiniteInput);
        }
        if source.layer == observer.layer && source.depth_cm == observer.depth_cm {
            return Err(CoupledSourceJumpError::CoincidentPoints);
        }
        let system = matching(self, source)?;
        let from_left =
            (observer.layer.get(), observer.depth_cm) < (source.layer.get(), source.depth_cm);
        let observed = basis_at(self, observer, from_left)?;
        response_from_bases(&system, &observed, from_left, jump)
    }
}

// Keep matching/propagation private. The same jet solve is used elsewhere in
// the small coupled implementation; no explicit inverse or adaptive basis.
fn response_from_bases(
    system: &Matrix<J>,
    observer: &Matrix<J>,
    from_left: bool,
    jump: [C; 4],
) -> Result<([C; 4], f64), CoupledSourceJumpError> {
    let values = sample_matrices(system).remove(0);
    let margin = matching_margin(values)?;
    let rhs = Matrix::from_fn(4, 1, |row, _| {
        system.get(row, 0).one_like().scale(-jump[row])
    });
    let coefficients = system.solve(&rhs);
    if !coefficients.all_finite() {
        return Err(CoupledSourceJumpError::NonFiniteOutput);
    }
    let result = observer.multiply(&coefficients.rows_in(if from_left { 0..2 } else { 2..4 }));
    if !result.all_finite() {
        return Err(CoupledSourceJumpError::NonFiniteOutput);
    }
    Ok((
        std::array::from_fn(|i| result.get(i, 0).value()[()]),
        margin,
    ))
}

fn matching_margin(values: DMatrix<C>) -> Result<f64, CoupledSourceJumpError> {
    if values
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(CoupledSourceJumpError::NonFiniteOutput);
    }
    let svd = nalgebra::SVD::try_new(values, false, false, f64::EPSILON, 10000)
        .ok_or(CoupledSourceJumpError::MatchingDecomposition)?;
    let largest = svd.singular_values.max();
    if !largest.is_finite() || largest <= 0. {
        return Err(CoupledSourceJumpError::MatchingDecomposition);
    }
    let relative_margin = svd.singular_values.min() / largest;
    if !relative_margin.is_finite() {
        return Err(CoupledSourceJumpError::MatchingDecomposition);
    }
    if relative_margin <= 64. * f64::EPSILON {
        return Err(CoupledSourceJumpError::UnresolvedMatching { relative_margin });
    }
    Ok(relative_margin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SeedJet;
    use ndarray::arr0;

    fn jets(values: &DMatrix<C>) -> Matrix<J> {
        Matrix::from_fn(values.nrows(), values.ncols(), |r, c| {
            <J as SeedJet>::constant(arr0(values[(r, c)]))
        })
    }

    #[test]
    fn source_jump_matching_failures_are_typed() {
        let mut n = DMatrix::<C>::identity(4, 4);
        for small in [0., f64::EPSILON] {
            n[(0, 0)] = C::from(small);
            assert!(matches!(
                matching_margin(n.clone()),
                Err(CoupledSourceJumpError::UnresolvedMatching { .. })
            ));
        }
        n[(0, 0)] = C::new(f64::NAN, 0.);
        assert!(matches!(
            matching_margin(n),
            Err(CoupledSourceJumpError::NonFiniteOutput)
        ));
    }

    #[test]
    fn source_jump_block_basis_gauge_covariance() {
        let n = DMatrix::from_fn(4, 4, |r, c| {
            C::new(
                if r == c { 2. } else { 0.1 * (r + c + 1) as f64 },
                0.07 * (r as f64 - c as f64),
            )
        });
        let gauge = DMatrix::from_fn(4, 4, |r, c| {
            if r / 2 != c / 2 {
                C::from(0.)
            } else if r == c {
                C::new(1.2 + r as f64 * 0.2, 0.3)
            } else {
                C::new(0.2, -0.1)
            }
        });
        let j = [
            C::new(0.2, 0.3),
            C::new(-0.1, 0.4),
            C::new(0.8, -0.2),
            C::new(-0.5, -0.3),
        ];
        for from_left in [true, false] {
            let o = DMatrix::from_fn(4, 2, |r, c| {
                C::new((r + c + 1) as f64 * 0.3, (r + 1) as f64 * -0.2)
            });
            let start = if from_left { 0 } else { 2 };
            let transformed_o = &o * gauge.view((start, start), (2, 2));
            let (a, _) = response_from_bases(&jets(&n), &jets(&o), from_left, j).unwrap();
            let (b, _) =
                response_from_bases(&jets(&(&n * &gauge)), &jets(&transformed_o), from_left, j)
                    .unwrap();
            for (a, b) in a.into_iter().zip(b) {
                assert!((a - b).norm() < 1e-11);
            }
        }
    }
}
