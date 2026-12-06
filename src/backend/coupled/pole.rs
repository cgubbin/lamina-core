//! Source-jump Green residues. Bases are analytic, never adaptively switched.
use super::{
    CoupledWorkspace,
    exponential::exponential,
    matrix::{Matrix, sample_matrices},
};
use crate::{FiniteLayerIndex, ModeJet1, PoleVariable, ScalarAlgebra};
use nalgebra::DMatrix;
use ndarray::Ix0;
use num_complex::Complex64 as C;

type J = ModeJet1<C, Ix0>;

/// A point strictly inside a finite layer, measured from its left interface.
#[derive(Clone, Copy, Debug)]
pub struct CoupledPolePoint {
    pub layer: FiniteLayerIndex,
    /// Depth in centimetres. Sources at interfaces require a separate contract.
    pub depth_cm: f64,
}

/// Search evidence on the selected sheet. Core does not establish this count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoupledPoleOrder {
    Unresolved,
    /// Reconciled local multiplicity, supplied by the discovery layer.
    Count(usize),
}

/// Rank-one response to psi(z_s+) - psi(z_s-) = j, psi=(Ex,Z0Hy,Ey,-Z0Hx).
#[derive(Clone, Debug)]
pub struct CoupledPoleResidue {
    pub variable: PoleVariable,
    pub source: CoupledPolePoint,
    pub observer: CoupledPolePoint,
    /// Res_s G. State-to-state entries have units cm^-1 for canonical s.
    pub residue: [[C; 4]; 4],
    /// Physical tangential right field in the unit SVD coefficient gauge.
    pub right_field: [C; 4],
    /// Analytic left source row. No conjugation is applied to source j.
    pub left_source: [C; 4],
    /// w N_s v. residue = -right_field * left_source / denominator.
    pub denominator: C,
    /// Singular-value ratio; actual left/right null residuals are also checked.
    pub relative_boundary_defect: f64,
    pub second_singular_ratio: f64,
    /// |w N_s v| / ||N_s||_F in unit left/right coefficient gauges.
    pub relative_transversality: f64,
}

/// A refusal is numerical unavailability, not physical infeasibility.
#[derive(Clone, Debug, thiserror::Error)]
pub enum CoupledPoleError {
    #[error("the coupled operation requires retained open coupled layers")]
    UnsupportedWorkspace,
    #[error("source or observer must lie strictly inside a finite layer")]
    InvalidPoint,
    #[error(
        "seed the declared canonical spectral coordinate with one and the held coordinate with zero"
    )]
    InvalidSpectralSeed,
    #[error("simple spectral order is not established: {0:?}")]
    SpectralOrder(CoupledPoleOrder),
    #[error("analytic propagation is nonfinite or loses directional basis rank")]
    UnusableBasis,
    #[error("no usable matching-system singular vectors")]
    NoNullVector,
    #[error("matching system is not at a pole: relative defect {0:e}")]
    NotAtPole(f64),
    #[error("geometrically degenerate matching system: second singular ratio {0:e}")]
    Degenerate(f64),
    #[error("simple-pole transversality unavailable: relative denominator {0:e}")]
    Transversality(f64),
    #[error("nonfinite residue")]
    NonFinite,
}

/// Analytic outgoing solutions at finite points. Forward/backward transfer
/// may lose rank in strongly evanescent stacks even when Scatter4 is usable.
pub(crate) fn basis_at<A>(
    workspace: &CoupledWorkspace<A>,
    point: CoupledPolePoint,
    from_left: bool,
) -> Result<Matrix<A>, CoupledPoleError>
where
    A: ScalarAlgebra<Scalar = C, Dimension = Ix0>,
{
    let retained = workspace
        .retained
        .as_ref()
        .ok_or(CoupledPoleError::UnsupportedWorkspace)?;
    let context = workspace.solution.context();
    if context.left.incoming.is_none()
        || context.right.incoming.is_none()
        || context.left.outgoing.rows() != 4
        || context.left.outgoing.columns() != 2
    {
        return Err(CoupledPoleError::UnsupportedWorkspace);
    }
    let (region, width) = retained
        .layers
        .get(point.layer.get())
        .ok_or(CoupledPoleError::InvalidPoint)?;
    let depth = point.depth_cm;
    if !depth.is_finite() || depth <= 0.0 || depth >= width.value()[()].re {
        return Err(CoupledPoleError::InvalidPoint);
    }
    let mut basis = if from_left {
        context.left.outgoing.clone()
    } else {
        context.right.outgoing.clone()
    };
    let mut propagate = |generator: &Matrix<A>, distance: &A| {
        basis = exponential(&generator.scale_by(&distance.scale(C::i()))).multiply(&basis);
    };
    let constant = width.one_like().scale(C::from(depth));
    if from_left {
        for (region, width) in &retained.layers[..point.layer.get()] {
            propagate(&region.generator, width);
        }
        propagate(&region.generator, &constant);
    } else {
        for (region, width) in retained.layers[point.layer.get() + 1..].iter().rev() {
            propagate(&region.generator, &width.negate());
        }
        propagate(&region.generator, &constant.subtract(width));
    }
    if !basis.all_finite() {
        return Err(CoupledPoleError::UnusableBasis);
    }
    let values = sample_matrices(&basis).remove(0);
    let svd = values.svd(false, false);
    let largest = svd.singular_values.max();
    let smallest = svd.singular_values.min();
    if !largest.is_finite() || largest <= 0.0 || smallest <= 1e-10 * largest {
        return Err(CoupledPoleError::UnusableBasis);
    }
    Ok(basis)
}

pub(crate) fn matching<A>(
    workspace: &CoupledWorkspace<A>,
    source: CoupledPolePoint,
) -> Result<Matrix<A>, CoupledPoleError>
where
    A: ScalarAlgebra<Scalar = C, Dimension = Ix0>,
{
    Ok(basis_at(workspace, source, true)?
        .hstack(&basis_at(workspace, source, false)?.scale(-C::from(1.0))))
}

impl CoupledWorkspace<J> {
    pub(crate) fn source_jump_residue(
        &self,
        variable: PoleVariable,
        order: CoupledPoleOrder,
        source: CoupledPolePoint,
        observer: CoupledPolePoint,
    ) -> Result<CoupledPoleResidue, CoupledPoleError> {
        if order != CoupledPoleOrder::Count(1) {
            return Err(CoupledPoleError::SpectralOrder(order));
        }
        let system = matching(self, source)?;
        let Factors {
            v,
            w,
            denominator,
            defect,
            second,
            relative,
        } = factors(&system)?;
        let from_left =
            (observer.layer.get(), observer.depth_cm) <= (source.layer.get(), source.depth_cm);
        let observer_basis = sample_matrices(&basis_at(self, observer, from_left)?).remove(0);
        let right = observer_basis * v.rows(if from_left { 0 } else { 2 }, 2);
        let right_field = std::array::from_fn(|r| right[(r, 0)]);
        let left_source = std::array::from_fn(|c| w[(0, c)]);
        let residue: [[C; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| -right_field[r] * left_source[c] / denominator)
        });
        if residue
            .iter()
            .flatten()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(CoupledPoleError::NonFinite);
        }
        Ok(CoupledPoleResidue {
            variable,
            source,
            observer,
            residue,
            right_field,
            left_source,
            denominator,
            relative_boundary_defect: defect,
            second_singular_ratio: second,
            relative_transversality: relative,
        })
    }
}

struct Factors {
    v: nalgebra::DVector<C>,
    w: nalgebra::RowDVector<C>,
    denominator: C,
    defect: f64,
    second: f64,
    relative: f64,
}
fn factors(system: &Matrix<J>) -> Result<Factors, CoupledPoleError> {
    let values = sample_matrices(system).remove(0);
    let rate = DMatrix::from_fn(4, 4, |r, c| system.get(r, c).first()[()]);
    if rate.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(CoupledPoleError::NonFinite);
    }
    let svd = nalgebra::SVD::try_new(values.clone(), false, true, f64::EPSILON, 10000)
        .ok_or(CoupledPoleError::NoNullVector)?;
    let mut indices = [0, 1, 2, 3];
    indices.sort_by(|&a, &b| svd.singular_values[a].total_cmp(&svd.singular_values[b]));
    let scale = svd.singular_values[indices[3]];
    if !scale.is_finite() || scale <= 0.0 {
        return Err(CoupledPoleError::NoNullVector);
    }
    let defect = svd.singular_values[indices[0]] / scale;
    let second = svd.singular_values[indices[1]] / scale;
    if second <= 1e-8 {
        return Err(CoupledPoleError::Degenerate(second));
    }
    if defect > 1e-8 {
        return Err(CoupledPoleError::NotAtPole(defect));
    }
    let v = svd
        .v_t
        .ok_or(CoupledPoleError::NoNullVector)?
        .row(indices[0])
        .adjoint();
    // Near an exact zero, a U column of N can be contaminated even when
    // sigma_min is tiny. Obtain the left null direction independently as a
    // right singular vector of N-adjoint, then check the actual residuals.
    let left = nalgebra::SVD::try_new(values.adjoint(), false, true, f64::EPSILON, 10000)
        .ok_or(CoupledPoleError::NoNullVector)?;
    let left_index = (0..4)
        .min_by(|&a, &b| left.singular_values[a].total_cmp(&left.singular_values[b]))
        .ok_or(CoupledPoleError::NoNullVector)?;
    let w = left
        .v_t
        .ok_or(CoupledPoleError::NoNullVector)?
        .row(left_index)
        .into_owned();
    check_null_directions(&values, scale, &v, &w)?;
    let denominator = (&w * &rate * &v)[(0, 0)];
    let relative = denominator.norm() / rate.norm();
    if !relative.is_finite() || relative <= 1e-10 {
        return Err(CoupledPoleError::Transversality(relative));
    }
    Ok(Factors {
        v,
        w,
        denominator,
        defect,
        second,
        relative,
    })
}

fn check_null_directions(
    values: &DMatrix<C>,
    scale: f64,
    v: &nalgebra::DVector<C>,
    w: &nalgebra::RowDVector<C>,
) -> Result<(), CoupledPoleError> {
    let right = (values * v).norm() / (scale * v.norm());
    let left = (w * values).norm() / (scale * w.norm());
    if !right.is_finite() || !left.is_finite() || right > 1e-8 || left > 1e-8 {
        return Err(CoupledPoleError::NoNullVector);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr0;
    fn diagonal(values: [f64; 4], rates: [f64; 4]) -> Matrix<J> {
        Matrix::from_fn(4, 4, |r, c| {
            J::from_parts(
                arr0(C::from(if r == c { values[r] } else { 0. })),
                arr0(C::from(if r == c { rates[r] } else { 0. })),
            )
        })
    }
    #[test]
    fn small_singular_value_does_not_qualify_an_inaccurate_null_direction() {
        let n = sample_matrices(&diagonal([0., 1., 1., 1.], [1., 0., 0., 0.])).remove(0);
        let v = nalgebra::DVector::from_column_slice(&[
            C::from(1.),
            C::from(0.),
            C::from(0.),
            C::from(0.),
        ]);
        let w = v.adjoint();
        assert!(check_null_directions(&n, 1., &v, &w).is_ok());
        let bad = nalgebra::RowDVector::from_row_slice(&[
            C::from(0.8),
            C::from(0.6),
            C::from(0.),
            C::from(0.),
        ]);
        assert!(matches!(
            check_null_directions(&n, 1., &v, &bad),
            Err(CoupledPoleError::NoNullVector)
        ));
        assert!(matches!(
            check_null_directions(&n, 1., &bad.adjoint(), &w),
            Err(CoupledPoleError::NoNullVector)
        ));
    }
    #[test]
    fn simple_pole_factors_distinguish_geometric_nullity_and_spectral_order() {
        assert!(factors(&diagonal([0., 1., 1., 1.], [1., 0., 0., 0.])).is_ok());
        // N=diag(s^2,1,1,1) at zero has nullity one but N_s is zero.
        assert!(matches!(
            factors(&diagonal([0., 1., 1., 1.], [0.; 4])),
            Err(CoupledPoleError::Transversality(_))
        ));
        assert!(matches!(
            factors(&diagonal([0., 0., 1., 1.], [1., 1., 0., 0.])),
            Err(CoupledPoleError::Degenerate(_))
        ));
        assert!(matches!(
            factors(&diagonal([1.; 4], [1.; 4])),
            Err(CoupledPoleError::NotAtPole(_))
        ));
    }
}
