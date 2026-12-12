//! Local scalar Maxwell-state ratio propagation, independent of backend choice.
use crate::{ScalarAlgebra, backend::transfer2::Transfer2Entries};
use ndarray::Ix0;
use num_complex::Complex64 as C;

/// Relative denominator diagnostics are numerical indicators, not error bounds.
#[derive(Clone, Copy, Debug)]
pub struct ScalarRatioSettings {
    pub minimum_denominator_condition: f64,
}
impl Default for ScalarRatioSettings {
    fn default() -> Self {
        Self {
            minimum_denominator_condition: 64.0 * f64::EPSILON,
        }
    }
}
#[derive(Clone, Debug)]
pub struct ScalarRatioStep<A> {
    /// Field derivative divided by the constitutive factor and field, in cm^-1.
    pub ratio: A,
    pub denominator_condition: f64,
    /// Modulus of exp(-2 alpha |d|), when the decaying chart is used.
    pub evanescent_attenuation: Option<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum ScalarRatioError {
    #[error("state-ratio inputs or conditioning settings are invalid")]
    InvalidInput,
    #[error("the scalar state-ratio chart is singular or unresolved")]
    SingularChart,
    #[error("evanescent attenuation is below the normal floating-point range")]
    AttenuationUnderflow,
    #[error("scalar state-ratio propagation produced nonfinite values or derivatives")]
    NonFinite,
}

fn condition(
    denominator: C,
    scale: f64,
    settings: ScalarRatioSettings,
) -> Result<f64, ScalarRatioError> {
    let value = denominator.norm() / scale.max(f64::MIN_POSITIVE);
    if !value.is_finite() {
        return Err(ScalarRatioError::NonFinite);
    }
    if value <= settings.minimum_denominator_condition {
        return Err(ScalarRatioError::SingularChart);
    }
    Ok(value)
}

/// Propagate y = u'/(f u) through a homogeneous scalar region.
///
/// q is the squared longitudinal angular wavenumber (cm^-2), f is relative
/// permeability for TE or relative permittivity for TM, and distance is signed
/// centimetres. y is interface-continuous for the corresponding scalar field.
/// Inputs may carry jets; their derivatives are propagated through the same
/// Maxwell state kernel as Transfer2. Values are scalar (Ix0), not spatial grids.
///
/// Negative-real q uses a decaying chart which retains exponentially small
/// corrections explicitly. Other q uses the shared entire state propagator.
/// A field node is a pole of this ratio chart: it is refused, not bypassed.
/// Subnormal/underflowed attenuation is explicitly unsupported. No global
/// analytic-domain or pole-isolation guarantee is made by this local operation.
/// Like other Rust numerical APIs, this requires the default IEEE environment.
/// Foreign callers must establish it before entering Rust; the public Python
/// interface supplies that boundary protection.
pub fn propagate_scalar_ratio<A>(
    ratio: &A,
    q: &A,
    factor: &A,
    distance: &A,
    settings: ScalarRatioSettings,
) -> Result<ScalarRatioStep<A>, ScalarRatioError>
where
    A: ScalarAlgebra<Scalar = C, Dimension = Ix0>,
{
    let value = |a: &A| a.value()[()];
    if ![ratio, q, factor, distance].iter().all(|a| a.all_finite())
        || value(factor) == C::ZERO
        || value(distance).im != 0.0
        || !settings.minimum_denominator_condition.is_finite()
        || settings.minimum_denominator_condition <= 0.0
        || settings.minimum_denominator_condition >= 1.0
    {
        return Err(ScalarRatioError::InvalidInput);
    }
    let (result, margin, attenuation) = if value(q).re < 0.0 && value(distance).re != 0.0 {
        let alpha = q.negate().sqrt();
        let sign = value(distance).re.signum();
        let a = alpha.divide(factor).scale(C::from(sign));
        let p = alpha.multiply(distance).scale(C::from(-2.0 * sign)).exp();
        let pm = value(&p).norm();
        if !p.all_finite() || !pm.is_finite() {
            return Err(ScalarRatioError::NonFinite);
        }
        if pm < f64::MIN_POSITIVE {
            return Err(ScalarRatioError::AttenuationUnderflow);
        }
        let denominator = a.add(ratio);
        let first = condition(
            value(&denominator),
            value(&a).norm() + value(ratio).norm(),
            settings,
        )?;
        let rp = a.subtract(ratio).divide(&denominator).multiply(&p);
        let denominator = rp.one_like().add(&rp);
        let second = condition(value(&denominator), 1.0 + value(&rp).norm(), settings)?;
        let correction = a.multiply(&rp).scale(C::from(2.0)).divide(&denominator);
        (a.subtract(&correction), first.min(second), Some(pm))
    } else {
        let matrix = Transfer2Entries::from_state_coefficients(q, factor, &distance.negate());
        let term = matrix.m12().multiply(ratio);
        let denominator = matrix.m11().add(&term);
        let margin = condition(
            value(&denominator),
            value(matrix.m11()).norm() + value(&term).norm(),
            settings,
        )?;
        (
            matrix
                .m21()
                .add(&matrix.m22().multiply(ratio))
                .divide(&denominator),
            margin,
            None,
        )
    };
    if !result.all_finite() {
        return Err(ScalarRatioError::NonFinite);
    }
    Ok(ScalarRatioStep {
        ratio: result,
        denominator_condition: margin,
        evanescent_attenuation: attenuation,
    })
}
