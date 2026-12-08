//! Spectral splitting of a Berreman generator.
//!
//! The `2m` eigenvalues of a generator `K` split into an *outgoing* (or
//! forward) set and its complement. Both sets enter only through monic
//! polynomials `f` (outgoing roots) and `g` (the others), with `f g` the
//! characteristic polynomial `p` of `K`. The spectral projector onto the
//! outgoing invariant subspace is a polynomial in `K`,
//!
//! ```text
//! P = a(K) g(K),   a g + b f = 1,   deg a, deg b < m,
//! ```
//!
//! from the Sylvester system of `(f, g)`, whose determinant is the resultant
//! of `f` and `g`. `P` is therefore analytic in the coefficients of `f` while
//! no outgoing root meets a remaining one, including where two outgoing roots
//! coincide (an isotropic region), and singular exactly where an outgoing and
//! a remaining root meet (a branch point or a layer cutoff).
//!
//! Callers that choose the split (real-axis exteriors, scattering layers)
//! classify the roots of each sample's values and refine the factors
//! through the jet algebra by Newton's method on `f g = p`, whose Jacobian is
//! the same Sylvester matrix.

//! Value diagnostics use a relative tolerance of 1e-6 for the factor-product
//! residual, Bezout residual, idempotency and commutator. Coefficients are
//! scaled by powers of max(1, ||K||_infinity), sample by sample. The factor
//! residual includes the discarded long-division remainder because it checks
//! the entire reconstructed characteristic polynomial. The column-equilibrated
//! Sylvester reciprocal condition indicator must exceed f64::EPSILON. Numerical
//! rank is counted above 1e-6 max(1, ||P||_infinity). These diagnostics delimit
//! finite-precision support and do not certify a spectral search region.
//!
//! Derivative components must remain finite. Accuracy of first and second
//! derivatives is independently exercised on analytic similarity references;
//! the value residuals alone do not bound derivative forward error.
//!
use nalgebra::{ComplexField, DMatrix, DVector, RealField};

use crate::{ComplexScalar, algebra::EntryAlgebra};

use super::matrix::{Matrix, sample_matrices};

/// Relative size of the imaginary part below which a root is classified by
/// the sign of its flux instead.
const REAL_ROOT_TOLERANCE: f64 = 1.0e-9;

/// Relative idempotency residual above which a projector is refused.
const PROJECTOR_TOLERANCE: f64 = 1.0e-6;

/// Newton steps refining factor jets from exact values: each step doubles
/// the derivative order that is exact, so three cover second-order jets.
const NEWTON_STEPS: usize = 3;

/// A monic polynomial `xᵐ + c_{m−1} xᵐ⁻¹ + … + c₀`, stored as `[c₀, …, c_{m−1}]`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Monic<A>(pub(crate) Vec<A>);

/// The direction a split selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direction {
    /// Roots with `Im n > 0`, or real roots carrying positive flux `S_z`.
    Forward,
    /// Roots with `Im n < 0`, or real roots carrying negative flux.
    Backward,
}

impl<A> Monic<A>
where
    A: EntryAlgebra,
{
    pub(crate) fn degree(&self) -> usize {
        self.0.len()
    }

    /// `Π (x − root)`.
    pub(crate) fn from_roots(roots: &[A], like: &A) -> Self {
        roots.iter().fold(Self(Vec::new()), |product, root| {
            product.multiply(&Self(vec![root.negate()]), like)
        })
    }

    /// The characteristic polynomial `det(x I − K)` by Faddeev–LeVerrier.
    pub(crate) fn characteristic(generator: &Matrix<A>) -> Self {
        let n = generator.rows();
        let like = generator.get(0, 0);
        let mut coefficients = vec![like.zero_like(); n];
        let mut previous = Matrix::zeros(n, n, like);
        let mut leading = like.one_like();
        for k in 1..=n {
            let current = generator.multiply(&previous).shift(&leading);
            let reciprocal: A::Scalar = nalgebra::convert(-1.0 / k as f64);
            leading = generator.trace_of_product(&current).scale(reciprocal);
            coefficients[n - k] = leading.clone();
            previous = current;
        }
        Self(coefficients)
    }

    /// The full coefficient list `[c₀, …, c_{m−1}, 1]`.
    fn full(&self, like: &A) -> Vec<A> {
        let mut full = self.0.clone();
        full.push(like.one_like());
        full
    }

    fn multiply(&self, rhs: &Self, like: &A) -> Self {
        let (lhs, rhs) = (self.full(like), rhs.full(like));
        let mut product = vec![like.zero_like(); lhs.len() + rhs.len() - 1];
        for (i, a) in lhs.iter().enumerate() {
            for (j, b) in rhs.iter().enumerate() {
                product[i + j] = product[i + j].add(&a.multiply(b));
            }
        }
        product.pop();
        Self(product)
    }

    /// The monic quotient of `self` by `divisor`; the remainder is dropped.
    pub(crate) fn quotient(&self, divisor: &Self, like: &A) -> Self {
        let (n, m) = (self.degree(), divisor.degree());
        let mut remainder = self.full(like);
        let divisor = divisor.full(like);
        let mut quotient = vec![like.zero_like(); n - m + 1];
        for k in (0..=n - m).rev() {
            let coefficient = remainder[k + m].clone();
            for (j, d) in divisor.iter().enumerate() {
                remainder[k + j] = remainder[k + j].subtract(&coefficient.multiply(d));
            }
            quotient[k] = coefficient;
        }
        quotient.pop();
        Self(quotient)
    }

    /// `f(K)` of a square matrix.
    pub(crate) fn of(&self, generator: &Matrix<A>) -> Matrix<A> {
        polynomial(&self.full(generator.get(0, 0)), generator)
    }
}

/// `Σ cᵢ Kⁱ` by Horner's rule.
fn polynomial<A>(coefficients: &[A], generator: &Matrix<A>) -> Matrix<A>
where
    A: EntryAlgebra,
{
    let n = generator.rows();
    coefficients.iter().rev().fold(
        Matrix::zeros(n, n, generator.get(0, 0)),
        |sum, coefficient| generator.multiply(&sum).shift(coefficient),
    )
}

/// Why a directional invariant-subspace construction was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ProjectorFailure {
    #[error("directional roots could not be selected or continued")]
    Selection,
    #[error("directional factors have incompatible dimensions")]
    Dimensions,
    #[error("directional factor or generator is non-finite")]
    NonFinite,
    #[error("directional factors do not reproduce the characteristic polynomial")]
    FactorResidual,
    #[error("the directional factor Sylvester system is ill-conditioned")]
    SylvesterCondition,
    #[error("the directional Bezout identity has excessive residual")]
    BezoutResidual,
    #[error("the directional projector is not idempotent")]
    Idempotency,
    #[error("the directional projector has the wrong numerical rank")]
    Rank,
    #[error("the directional projector does not commute with its generator")]
    Invariance,
}

/// Value-level diagnostics for one sample of an accepted split.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ProjectorEvidence {
    pub(crate) factor_residual: f64,
    pub(crate) sylvester_rcond: f64,
    pub(crate) complementary_gap: f64,
    pub(crate) bezout_residual: f64,
    pub(crate) idempotency: f64,
    pub(crate) rank: usize,
    pub(crate) invariance: f64,
}

/// An outgoing (or forward) factor `f`, its complement `g`, and the
/// projector onto the outgoing invariant subspace.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Split<A> {
    pub(crate) outgoing: Monic<A>,
    pub(crate) projector: Matrix<A>,
    pub(crate) evidence: Vec<ProjectorEvidence>,
}

impl<A> Split<A>
where
    A: EntryAlgebra,
{
    /// The split of `generator` whose outgoing roots are the roots of
    /// `outgoing`, returning the cause when its factors or projector fail
    /// numerical validation.
    pub(crate) fn from_factor(
        generator: &Matrix<A>,
        outgoing: Monic<A>,
    ) -> Result<Self, ProjectorFailure> {
        let like = generator.get(0, 0);
        if outgoing.degree() * 2 != generator.rows() {
            return Err(ProjectorFailure::Dimensions);
        }
        let complement = Monic::characteristic(generator).quotient(&outgoing, like);
        Self::new(generator, outgoing, &complement)
    }

    /// The split of `generator` into roots of the given direction, chosen
    /// sample by sample from the values of `reference` and continued to
    /// `generator` (see [`continued`]), then refined through the jets;
    /// A selection failure means a sample has no usable directional split.
    pub(crate) fn select(
        generator: &Matrix<A>,
        reference: &Matrix<A>,
        direction: Direction,
    ) -> Result<Self, ProjectorFailure> {
        let ordered = sample_matrices(generator)
            .iter()
            .zip(&sample_matrices(reference))
            .map(|(sample, reference)| continued(sample, reference, direction))
            .collect::<Option<Vec<_>>>()
            .ok_or(ProjectorFailure::Selection)?;
        Self::from_ordered(generator, &ordered)
    }

    /// The split of `generator` whose chosen roots are the first half of
    /// each sample's `ordered` roots, refined through the jets.
    pub(crate) fn from_ordered(
        generator: &Matrix<A>,
        ordered: &[Vec<A::Scalar>],
    ) -> Result<Self, ProjectorFailure> {
        let like = generator.get(0, 0);
        let characteristic = Monic::characteristic(generator);
        let (mut outgoing, mut complement) =
            factors(generator, ordered).ok_or(ProjectorFailure::Dimensions)?;

        for _ in 0..NEWTON_STEPS {
            let residual = outgoing.multiply(&complement, like);
            let residual: Vec<A> = residual
                .0
                .iter()
                .zip(&characteristic.0)
                .map(|(product, target)| product.subtract(target))
                .collect();
            let step = sylvester(&outgoing, &complement, like).solve(&Matrix::from_fn(
                residual.len(),
                1,
                |row, _| residual[row].clone(),
            ));
            let m = outgoing.degree();
            for index in 0..m {
                outgoing.0[index] = outgoing.0[index].subtract(step.get(index, 0));
                complement.0[index] = complement.0[index].subtract(step.get(m + index, 0));
            }
        }

        Self::new(generator, outgoing, &complement)
    }

    fn new(
        generator: &Matrix<A>,
        outgoing: Monic<A>,
        complement: &Monic<A>,
    ) -> Result<Self, ProjectorFailure> {
        let like = generator.get(0, 0);
        let m = outgoing.degree();
        let unit = Matrix::from_fn(2 * m, 1, |row, _| {
            if row == 0 {
                like.one_like()
            } else {
                like.zero_like()
            }
        });
        let system = sylvester(&outgoing, complement, like);
        if !system.all_finite() || !generator.all_finite() {
            return Err(ProjectorFailure::NonFinite);
        }
        let bezout = system.solve(&unit);
        let interpolant: Vec<A> = (0..m).map(|index| bezout.get(index, 0).clone()).collect();
        let projector = polynomial(&interpolant, generator).multiply(&complement.of(generator));
        if !projector.all_finite() || !bezout.all_finite() {
            return Err(ProjectorFailure::NonFinite);
        }

        // Check each sample against its own scale. A large nonnormal sample
        // must not relax acceptance of a different sample in the batch.
        let characteristic = Monic::characteristic(generator);
        let product = outgoing.multiply(complement, like);
        let coefficient_values = |coefficients: &[A]| {
            coefficients
                .iter()
                .map(|entry| entry.sample_values().collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let actual = coefficient_values(&product.0);
        let expected = coefficient_values(&characteristic.0);
        let generators = sample_matrices(generator);
        let projectors = sample_matrices(&projector);
        let outgoing_values = coefficient_values(&outgoing.0);
        let complementary_values = coefficient_values(&complement.0);
        let systems = sample_matrices(&system);
        let solutions = sample_matrices(&bezout);
        let mut evidence = Vec::with_capacity(generators.len());
        for (sample, (k, p)) in generators.iter().zip(&projectors).enumerate() {
            let mut factor_residual = 0.0_f64;
            let coordinate_scale = row_sum_norm(k).max(1.0);
            for (degree, (a, b)) in actual.iter().zip(&expected).enumerate() {
                // Dividing repeatedly avoids overflowing a scale power.
                let mut error = try_f64((a[sample] - b[sample]).modulus());
                for _ in degree..generator.rows() {
                    error /= coordinate_scale;
                }
                if !error.is_finite() {
                    return Err(ProjectorFailure::NonFinite);
                }
                factor_residual = factor_residual.max(error);
            }
            if factor_residual > PROJECTOR_TOLERANCE {
                return Err(ProjectorFailure::FactorResidual);
            }
            let roots = |coefficients: &[Vec<A::Scalar>]| {
                let degree = coefficients.len();
                let companion = DMatrix::from_fn(degree, degree, |row, column| {
                    if row == 0 {
                        -coefficients[degree - 1 - column][sample]
                    } else if row == column + 1 {
                        nalgebra::convert(1.0)
                    } else {
                        nalgebra::convert(0.0)
                    }
                });
                eigenvalues(&companion).ok_or(ProjectorFailure::Selection)
            };
            let forward_roots = roots(&outgoing_values)?;
            let backward_roots = roots(&complementary_values)?;
            let root_scale = forward_roots
                .iter()
                .chain(backward_roots.iter())
                .map(|root| try_f64(root.modulus()))
                .fold(f64::MIN_POSITIVE, f64::max);
            let complementary_gap = forward_roots
                .iter()
                .flat_map(|a| {
                    backward_roots
                        .iter()
                        .map(move |b| try_f64((*a - *b).modulus()) / root_scale)
                })
                .fold(f64::INFINITY, f64::min);
            let matrix = &systems[sample];
            // Column equilibration removes arbitrary polynomial-coordinate
            // magnitudes from this condition indicator.
            let mut equilibrated = matrix.clone();
            // Replace x by scale*y before estimating conditioning. Different
            // powers of a dimensional spectral coordinate otherwise make
            // equivalent wavelength scales appear numerically ineligible.
            let spectral_scale = root_scale.max(f64::MIN_POSITIVE);
            for row in 0..2 * m {
                for column in 0..2 * m {
                    let shift = column % m;
                    if let Some(degree) = row.checked_sub(shift) {
                        if degree < m {
                            let divisor: A::Scalar = nalgebra::convert(spectral_scale);
                            for _ in degree..m {
                                equilibrated[(row, column)] /= divisor;
                            }
                        }
                    }
                }
            }
            for mut column in equilibrated.column_iter_mut() {
                let norm = column.norm();
                if norm > nalgebra::convert(0.0) {
                    column /= A::Scalar::from_real(norm);
                }
            }
            let singular = equilibrated.svd(false, false).singular_values.map(try_f64);
            let sylvester_rcond = singular.min() / singular.max();
            if !sylvester_rcond.is_finite() || sylvester_rcond <= f64::EPSILON {
                return Err(ProjectorFailure::SylvesterCondition);
            }
            let solution = &solutions[sample];
            let mut rhs = DMatrix::zeros(2 * m, 1);
            rhs[(0, 0)] = nalgebra::convert(1.0);
            let bezout_residual = row_sum_norm(&(matrix * solution - &rhs))
                / (row_sum_norm(matrix) * row_sum_norm(solution) + 1.0);
            if !bezout_residual.is_finite() || bezout_residual > PROJECTOR_TOLERANCE {
                return Err(ProjectorFailure::BezoutResidual);
            }
            let p_scale = row_sum_norm(p).max(1.0);
            let idempotency = row_sum_norm(&(p * p - p)) / p_scale;
            if !idempotency.is_finite() || idempotency > PROJECTOR_TOLERANCE {
                return Err(ProjectorFailure::Idempotency);
            }
            let singular = p.clone().svd(false, false).singular_values.map(try_f64);
            // For an exact oblique projector its nonzero singular values
            // are at least one. The observed idempotency defect determines
            // the noise floor around the zero singular values.
            let rank = singular
                .iter()
                .filter(|&&s| s > PROJECTOR_TOLERANCE * p_scale)
                .count();
            if rank != m {
                return Err(ProjectorFailure::Rank);
            }
            let invariance = row_sum_norm(&(k * p - p * k)) / (row_sum_norm(k).max(1.0) * p_scale);
            if !invariance.is_finite() || invariance > PROJECTOR_TOLERANCE {
                return Err(ProjectorFailure::Invariance);
            }
            evidence.push(ProjectorEvidence {
                factor_residual,
                sylvester_rcond,
                complementary_gap,
                bezout_residual,
                idempotency,
                rank,
                invariance,
            });
        }
        Ok(Self {
            outgoing,
            projector,
            evidence,
        })
    }
}

/// The Sylvester matrix `S` with `S [a; b] = a g + b f` for `deg a, deg b < m`.
fn sylvester<A>(f: &Monic<A>, g: &Monic<A>, like: &A) -> Matrix<A>
where
    A: EntryAlgebra,
{
    let m = f.degree();
    let (f, g) = (f.full(like), g.full(like));
    Matrix::from_fn(2 * m, 2 * m, |row, column| {
        let (polynomial, shift) = if column < m {
            (&g, column)
        } else {
            (&f, column - m)
        };
        row.checked_sub(shift)
            .and_then(|degree| polynomial.get(degree))
            .map_or_else(|| like.zero_like(), Clone::clone)
    })
}

/// The factors of the first and the second half of each sample's ordered
/// roots, with the roots lifted as constants.
fn factors<A>(generator: &Matrix<A>, ordered: &[Vec<A::Scalar>]) -> Option<(Monic<A>, Monic<A>)>
where
    A: EntryAlgebra,
{
    let like = generator.get(0, 0);
    let lifted = (0..generator.rows())
        .map(|k| {
            let values = ordered
                .iter()
                .map(|roots| roots.get(k).copied())
                .collect::<Option<Vec<_>>>()?;
            A::from_sample_values(like, values)
        })
        .collect::<Option<Vec<A>>>()?;
    let (chosen, rest) = lifted.split_at(generator.rows() / 2);
    Some((
        Monic::from_roots(chosen, like),
        Monic::from_roots(rest, like),
    ))
}

/// The roots of one sample's generator, those in `direction` first, or
/// `None` when they do not split evenly.
pub(crate) fn classify<C: ComplexScalar>(
    generator: &DMatrix<C>,
    direction: Direction,
) -> Option<Vec<C>> {
    let roots = eigenvalues(generator)?;
    let scale = roots
        .iter()
        .map(|root| try_f64(root.modulus()))
        .fold(f64::MIN_POSITIVE, f64::max);
    let mut forward = Vec::new();
    for root in roots.iter().copied() {
        let imaginary = try_f64(root.imaginary());
        forward.push(if imaginary.abs() > REAL_ROOT_TOLERANCE * scale {
            imaginary > 0.0
        } else {
            flux(generator, root, scale)? > 0.0
        });
    }
    let wanted = direction == Direction::Forward;
    let (chosen, rest): (Vec<_>, Vec<_>) = roots
        .iter()
        .zip(forward)
        .partition(|(_, forward)| *forward == wanted);
    (chosen.len() == roots.len() / 2).then(|| {
        chosen
            .into_iter()
            .chain(rest)
            .map(|(root, _)| *root)
            .collect()
    })
}

/// The roots of `generator` continued from the split of `reference` (the
/// same matrix on the real axis): each root takes the class of the reference
/// root it is matched to by the assignment of least total distance, so the
/// split is continuous while no root of one class meets one of the other.
fn continued<C: ComplexScalar>(
    generator: &DMatrix<C>,
    reference: &DMatrix<C>,
    direction: Direction,
) -> Option<Vec<C>> {
    let targets = classify(reference, direction)?;
    matched(generator, &targets)
}

/// The roots of `generator` in the order of `targets`, by the assignment of
/// least total distance.
pub(crate) fn matched<C: ComplexScalar>(generator: &DMatrix<C>, targets: &[C]) -> Option<Vec<C>> {
    let roots = eigenvalues(generator)?;
    let cost = |order: &Vec<usize>| -> f64 {
        order
            .iter()
            .zip(targets)
            .map(|(&k, target)| try_f64((roots[k] - *target).modulus()))
            .sum()
    };
    let best = with_permutations(roots.len(), |orders| {
        orders
            .iter()
            .min_by(|a, b| cost(a).total_cmp(&cost(b)))
            .cloned()
    })?;
    Some(best.into_iter().map(|k| roots[k]).collect())
}

/// `f` of every ordering of `0..n` in the order of [`permutations`], built
/// once for the orders of the 2×2 and 4×4 generators.
fn with_permutations<R>(n: usize, f: impl FnOnce(&[Vec<usize>]) -> R) -> R {
    static SMALL: std::sync::OnceLock<[Vec<Vec<usize>>; 5]> = std::sync::OnceLock::new();
    match SMALL
        .get_or_init(|| std::array::from_fn(permutations))
        .get(n)
    {
        Some(orders) => f(orders),
        None => f(&permutations(n)),
    }
}

/// The least distance between a root of the first half of `roots` and one
/// of the second half.
pub(crate) fn separation<C: ComplexScalar>(roots: &[C]) -> f64 {
    let (chosen, rest) = roots.split_at(roots.len() / 2);
    chosen
        .iter()
        .flat_map(|a| rest.iter().map(move |b| try_f64((*a - *b).modulus())))
        .fold(f64::INFINITY, f64::min)
}

/// Every ordering of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    permutations(n - 1)
        .into_iter()
        .flat_map(|shorter| {
            (0..n).map(move |position| {
                let mut order = shorter.clone();
                order.insert(position, n - 1);
                order
            })
        })
        .collect()
}

fn eigenvalues<C: ComplexScalar>(generator: &DMatrix<C>) -> Option<DVector<C>> {
    // The ordinary iteration is unchanged when it converges promptly. Avoid
    // spending the full budget repeatedly on stalled spectral search probes.
    if let Some(schur) =
        nalgebra::Schur::try_new(generator.clone(), nalgebra::convert(f64::EPSILON), 64)
    {
        return schur.eigenvalues();
    }
    translated_eigenvalues(generator).or_else(|| {
        // Retain the original long solve when the bounded retry is unusable.
        nalgebra::Schur::try_new(generator.clone(), nalgebra::convert(f64::EPSILON), 10_000)?
            .eigenvalues()
    })
}

/// Retry QR after a scalar translation. `spec(K + s I) - s = spec(K)`:
/// this changes the numerical iteration, not the physical Maxwell operator.
/// In particular it adds neither material loss nor a displacement of beta.
fn translated_eigenvalues<C: ComplexScalar>(generator: &DMatrix<C>) -> Option<DVector<C>> {
    let scale = generator
        .iter()
        .map(|v| v.modulus())
        .reduce(|a, b| a.max(b))?;
    if !try_f64(scale.clone()).is_finite() || try_f64(scale.clone()) <= 0.0 {
        return None;
    }
    let scale = C::from_real(scale);
    let shift = C::i() * scale;
    let translated = generator + DMatrix::identity(generator.nrows(), generator.ncols()) * shift;
    if translated.iter().any(|v| !try_f64(v.modulus()).is_finite()) {
        return None;
    }
    let roots = nalgebra::Schur::try_new(translated, nalgebra::convert(f64::EPSILON), 10_000)?
        .eigenvalues()?
        .map(|root| root - shift);
    // Check the ORIGINAL generator. This backward residual is only a seed
    // check; factor, flux, rank and projector diagnostics still follow.
    let normalized = generator / scale;
    for root in roots.iter() {
        let lambda = *root / scale;
        let magnitude = try_f64(lambda.modulus());
        if !magnitude.is_finite() || magnitude > generator.nrows() as f64 * (1.0 + 1.0e-10) {
            return None;
        }
        let residual = try_f64(
            (&normalized - DMatrix::identity(generator.nrows(), generator.ncols()) * lambda)
                .determinant()
                .modulus(),
        ) / (1.0 + magnitude).powi(generator.nrows() as i32);
        if !residual.is_finite() || residual > 1.0e-10 {
            return None;
        }
    }
    Some(roots)
}

/// `Re(x† Γ x)` near the real root `root`, by two inverse iterations.
/// Coordinate seeds avoid a fixed seed being orthogonal to the eigenspace;
/// `Γ` pairs the components `(2k, 2k + 1)`.
fn flux<C: ComplexScalar>(generator: &DMatrix<C>, root: C, scale: f64) -> Option<f64> {
    let n = generator.nrows();
    let shift = root + nalgebra::convert::<f64, C>(1.0e-7 * scale);
    let shifted = generator - DMatrix::identity(n, n) * shift;
    let factor = shifted.lu();
    let first = factor.solve(&DMatrix::identity(n, n))?;
    let iterated = factor.solve(&first)?;
    let column = (0..n).max_by(|&a, &b| {
        try_f64(iterated.column(a).norm_squared())
            .total_cmp(&try_f64(iterated.column(b).norm_squared()))
    })?;
    let mut vector = iterated.column(column).into_owned();
    let magnitude = vector.norm();
    let real_magnitude = try_f64(magnitude.clone());
    if !real_magnitude.is_finite() || real_magnitude == 0.0 {
        return None;
    }
    vector.unscale_mut(magnitude);
    let flux = (0..n / 2).fold(C::zero(), |sum, pair| {
        sum + vector[2 * pair].conjugate() * vector[2 * pair + 1]
    });
    let flux = try_f64(flux.real());
    flux.is_finite().then_some(flux)
}

/// The largest absolute row sum; NaN when a value is not finite.
fn row_sum_norm<C: ComplexScalar>(matrix: &DMatrix<C>) -> f64 {
    matrix
        .row_iter()
        .map(|row| row.iter().map(|value| try_f64(value.abs())).sum::<f64>())
        .fold(0.0, |a, b| {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        })
}

pub(crate) fn try_f64<R: nalgebra::RealField>(value: R) -> f64 {
    nalgebra::try_convert::<_, f64>(value).unwrap_or(f64::NAN)
}

/// The smallest ratio of the smallest to the largest singular value of a
/// basis over every sample: the conditioning of a reference-built basis.
pub(crate) fn conditioning<A>(basis: &Matrix<A>) -> f64
where
    A: EntryAlgebra,
{
    sample_matrices(basis)
        .into_iter()
        .map(|sample| {
            nalgebra::SVD::try_new(
                sample,
                false,
                false,
                nalgebra::convert(f64::EPSILON),
                10_000,
            )
            .map_or(0.0, |svd| {
                let values = svd.singular_values.map(try_f64);
                let largest = values.max();
                if largest > 0.0 && values.iter().all(|value| value.is_finite()) {
                    values.min() / largest
                } else {
                    0.0
                }
            })
        })
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use num_complex::Complex64 as C;

    use super::*;
    use crate::{
        backend::coupled::berreman::tests::{J, full, jet, random, random_tensor, region},
        material::ConstitutiveTensor,
    };

    fn isotropic(epsilon: C) -> [ConstitutiveTensor<J>; 2] {
        [
            ConstitutiveTensor::Isotropic(jet(epsilon)),
            ConstitutiveTensor::Isotropic(jet(C::new(1.0, 0.0))),
        ]
    }

    #[test]
    fn real_root_classification_survives_an_orthogonal_trial_vector() {
        for n in [2, 4] {
            for scale in [1e-6, 1.0, 4e4] {
                let generator = DMatrix::from_fn(n, n, |row, column| {
                    C::new(
                        if row / 2 == column / 2 && row != column {
                            scale
                        } else {
                            0.0
                        },
                        0.0,
                    )
                });
                let forward = classify(&generator, Direction::Forward).unwrap();
                let backward = classify(&generator, Direction::Backward).unwrap();
                assert!(forward[..n / 2].iter().all(|root| root.re > 0.0));
                assert!(forward[n / 2..].iter().all(|root| root.re < 0.0));
                assert!(backward[..n / 2].iter().all(|root| root.re < 0.0));
                assert!(flux(&generator, C::new(scale, 0.0), scale).unwrap() > 0.0);
                assert!(flux(&generator, C::new(-scale, 0.0), scale).unwrap() < 0.0);
            }
        }
        // Negative control: the old all-ones seed remains wholly in the
        // forward subspace despite shifting near the backward root.
        let generator = DMatrix::from_fn(4, 4, |row, column| {
            C::new(
                if row / 2 == column / 2 && row != column {
                    1.0
                } else {
                    0.0
                },
                0.0,
            )
        });
        let shifted = &generator - DMatrix::identity(4, 4) * C::new(-1.0 + 1e-7, 0.0);
        let factor = shifted.lu();
        let first = factor
            .solve(&DVector::from_element(4, C::new(1.0, 0.0)))
            .unwrap();
        let old = factor.solve(&first).unwrap();
        let old_flux = (old[0].conj() * old[1] + old[2].conj() * old[3]).re;
        assert!(old_flux > 0.0);
        assert!(flux(&generator, C::new(-1.0, 0.0), 1.0).unwrap() < 0.0);
    }

    #[test]
    fn characteristic_polynomial_vanishes_at_the_eigenvalues() {
        let mut seed = 3;
        let tensors = [
            full(std::array::from_fn(|_| {
                std::array::from_fn(|_| random(&mut seed) + C::new(2.0, 0.0))
            })),
            full(std::array::from_fn(|_| {
                std::array::from_fn(|_| random(&mut seed) + C::new(1.0, 0.0))
            })),
        ];
        let generator = region(&tensors, 0.3).generator;
        let characteristic = Monic::characteristic(&generator);
        let sample = &sample_matrices(&generator)[0];
        for root in sample.clone().schur().eigenvalues().unwrap().iter() {
            let value = characteristic
                .0
                .iter()
                .rev()
                .fold(C::new(1.0, 0.0), |sum, c| sum * root + c.value()[()]);
            assert!(value.norm() < 1e-12, "{value}");
        }
    }

    #[test]
    fn degenerate_isotropic_exterior_projects_onto_te_and_tm_waves() {
        // An isotropic exterior has the double outgoing root κ: the
        // projector is analytic there and takes E_y and η_y to the TE and
        // TM outgoing waves.
        let epsilon = C::new(2.25, 0.0);
        let xi = 0.4;
        let generator = region(&isotropic(epsilon), xi).generator;
        let kappa = (epsilon - xi * xi).sqrt();
        let outgoing = Monic::from_roots(&[jet(kappa), jet(kappa)], &jet(kappa));
        let split = Split::from_factor(&generator, outgoing).unwrap();
        let p = |row, column| split.projector.get(row, column).value()[()];
        let half = C::new(0.5, 0.0);

        // TE: (E_y, −η_x) = (1, κ)/2; TM: (E_x, η_y) = (κ/ε, 1)/2.
        assert!((p(2, 2) - half).norm() < 1e-14);
        assert!((p(3, 2) - kappa * half).norm() < 1e-14);
        assert!((p(1, 1) - half).norm() < 1e-14);
        assert!((p(0, 1) - kappa / epsilon * half).norm() < 1e-14);
        for (row, column) in [(0, 2), (1, 2), (2, 1), (3, 1)] {
            assert!(p(row, column).norm() < 1e-14);
        }
    }

    #[test]
    fn inconsistent_branch_is_refused() {
        let generator = region(&isotropic(C::new(2.25, 0.0)), 0.4).generator;
        let wrong = Monic::from_roots(
            &[jet(C::new(1.0, 0.0)), jet(C::new(1.3, 0.0))],
            generator.get(0, 0),
        );
        assert_eq!(
            Split::from_factor(&generator, wrong).unwrap_err(),
            ProjectorFailure::FactorResidual
        );
    }

    #[test]
    fn selected_split_matches_the_supplied_split() {
        let mut seed = 5;
        let tensors = [
            random_tensor(&mut seed, true),
            random_tensor(&mut seed, true),
        ];
        let generator = region(&tensors.map(full), 0.3).generator;
        let selected = Split::select(&generator, &generator, Direction::Forward).unwrap();
        let supplied = Split::from_factor(&generator, selected.outgoing.clone()).unwrap();
        let difference = selected
            .projector
            .subtract(&supplied.projector)
            .value_norm();
        assert!(difference < 1e-10, "{difference}");
    }

    #[test]
    fn layer_cutoff_is_degenerate() {
        // At ξ² = ε the forward and backward roots meet at zero.
        let generator = region(&isotropic(C::new(2.25, 0.0)), 1.5).generator;
        assert!(Split::select(&generator, &generator, Direction::Forward).is_err());
    }
}

#[cfg(test)]
mod audit_projectors {
    use super::*;
    use crate::backend::coupled::berreman::tests::{J, jet};
    use num_complex::Complex64 as C;

    #[test]
    fn separated_jordan_group_matches_similarity_projector() {
        for shear in [0.0, 1.0, 100.0] {
            // K = S diag(J_+(1), J_-(-1)) S^-1,
            // S = [[I, shear I], [0,I]]. The reference is S diag(I,0) S^-1.
            let k = Matrix::<J>::from_fn(4, 4, |r, c| {
                let value = if r == c {
                    if r < 2 { 1.0 } else { -1.0 }
                } else if (r, c) == (0, 1) || (r, c) == (2, 3) {
                    1.0
                } else if r < 2 && c == r + 2 {
                    -2.0 * shear
                } else {
                    0.0
                };
                jet(C::from(value))
            });
            let factor = Monic::from_roots(&[jet(C::from(1.0)), jet(C::from(1.0))], k.get(0, 0));
            let supplied = Split::from_factor(&k, factor).unwrap();
            let ordered = vec![vec![
                C::from(1.0),
                C::from(1.0),
                C::from(-1.0),
                C::from(-1.0),
            ]];
            let refined = Split::from_ordered(&k, &ordered).unwrap();
            let expected = Matrix::<J>::from_fn(4, 4, |r, c| {
                jet(C::from(if r == c && r < 2 {
                    1.0
                } else if r < 2 && c == r + 2 {
                    -shear
                } else {
                    0.0
                }))
            });
            let value = &sample_matrices(&k)[0];
            let identity = DMatrix::identity(4, 4);
            let mut contour = DMatrix::zeros(4, 4);
            for step in 0..256 {
                let radius = C::from_polar(0.5, std::f64::consts::TAU * step as f64 / 256.0);
                let resolvent = (&identity * (C::from(1.0) + radius) - value)
                    .try_inverse()
                    .unwrap();
                contour += resolvent * (radius / 256.0);
            }
            for split in [supplied, refined] {
                assert!(split.projector.subtract(&expected).value_norm() < 1e-10);
                let value = &sample_matrices(&split.projector)[0];
                assert!(row_sum_norm(&(value - &contour)) < 1e-10);
            }
        }
    }
}

#[cfg(test)]
mod audit_projector_derivatives {
    use super::*;
    use crate::ScalarAlgebra;
    use crate::test_support::jet::HoloJ2;
    use ndarray::arr0;
    use num_complex::Complex64 as C;

    #[test]
    fn nonlinear_similarity_has_exact_first_and_second_projector_rates() {
        let t = 0.7;
        let constant = |x| HoloJ2::constant(arr0(C::from(x)));
        let shear = HoloJ2::from_parts(
            arr0(C::from(t * t)),
            arr0(C::from(2.0 * t)),
            arr0(C::from(2.0)),
        );
        let k = Matrix::from_fn(4, 4, |r, c| {
            if r == c {
                constant(if r < 2 { 1.0 } else { -1.0 })
            } else if c == r + 2 {
                ScalarAlgebra::scale(&shear, C::from(-2.0))
            } else {
                constant(0.0)
            }
        });
        let ordered = vec![vec![
            C::from(1.0),
            C::from(1.0),
            C::from(-1.0),
            C::from(-1.0),
        ]];
        let split = Split::from_ordered(&k, &ordered).unwrap();
        for r in 0..4 {
            for c in 0..4 {
                let p = split.projector.get(r, c);
                let active = c == r + 2;
                let value = if r == c && r < 2 {
                    1.0
                } else if active {
                    -t * t
                } else {
                    0.0
                };
                assert!((p.value()[()] - value).norm() < 1e-12);
                assert!((p.first()[()] - if active { -2.0 * t } else { 0.0 }).norm() < 1e-12);
                assert!((p.second()[()] - if active { -2.0 } else { 0.0 }).norm() < 1e-12);
            }
        }
    }
}

#[cfg(test)]
mod audit_factor_failures {
    use super::*;
    use crate::backend::coupled::berreman::tests::{J, jet};
    use num_complex::Complex64 as C;

    #[test]
    fn wrong_multiplicity_cannot_pass_as_an_idempotent_zero_projector() {
        let k = Matrix::<J>::from_fn(4, 4, |r, c| {
            jet(C::from(if r == c {
                if r < 2 { 1.0 } else { -1.0 }
            } else {
                0.0
            }))
        });
        let wrong = Monic::from_roots(&[jet(C::from(1.0))], k.get(0, 0));
        assert_eq!(
            Split::from_factor(&k, wrong).unwrap_err(),
            ProjectorFailure::Dimensions
        );
        // The requested groups overlap at +1. Their Sylvester system
        // is singular despite a valid characteristic product.
        let f = Monic::from_roots(&[jet(C::from(1.0)), jet(C::from(-1.0))], k.get(0, 0));
        assert!(Split::from_factor(&k, f).is_err());
        let colliding = vec![vec![
            C::from(1.0),
            C::from(-1.0),
            C::from(1.0),
            C::from(-1.0),
        ]];
        assert!(Split::from_ordered(&k, &colliding).is_err());
    }

    #[test]
    fn independent_complementary_gap_sweep_records_condition_loss() {
        for gap in [1e6, 1.0, 1e-2, 1e-4, 1e-6] {
            let k = Matrix::<J>::from_fn(4, 4, |r, c| {
                jet(C::from(if r == c {
                    if r < 2 { gap } else { -gap }
                } else {
                    0.0
                }))
            });
            let f = Monic::from_roots(&[jet(C::from(gap)), jet(C::from(gap))], k.get(0, 0));
            let split = Split::from_factor(&k, f).unwrap();
            let e = &split.evidence[0];
            assert_eq!(e.rank, 2);
            assert!(e.factor_residual < 1e-12 && e.bezout_residual < 1e-12);
            assert!(e.sylvester_rcond > 0.0);
            for r in 0..4 {
                for c in 0..4 {
                    let expected = if r == c && r < 2 { 1.0 } else { 0.0 };
                    assert!((split.projector.get(r, c).value()[()] - expected).norm() < 1e-10);
                }
            }
        }
    }
    #[test]
    fn a_large_sample_cannot_hide_an_inconsistent_small_sample() {
        use crate::algebra::{ArrayJet0, RealParameter};
        use ndarray::{Ix1, arr1};
        type Batch = ArrayJet0<C, Ix1, RealParameter>;
        let entry = |small: f64, large: f64| Batch::new(arr1(&[C::from(small), C::from(large)]));
        let k = Matrix::from_fn(4, 4, |r, c| {
            if r == c {
                let sign = if r < 2 { 1.0 } else { -1.0 };
                entry(sign, sign * 1e6)
            } else {
                entry(0.0, 0.0)
            }
        });
        let f = Monic::from_roots(&[entry(1.1, 1e6), entry(1.2, 1e6)], k.get(0, 0));
        assert_eq!(
            Split::from_factor(&k, f).unwrap_err(),
            ProjectorFailure::FactorResidual
        );
    }
}

#[cfg(test)]
#[path = "schur_tests.rs"]
mod schur_tests;
