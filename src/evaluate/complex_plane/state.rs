use nalgebra::ComplexField;
use ndarray::Dimension;
use num_traits::{FromPrimitive, One};

#[cfg(test)]
use crate::observable::IsotropicConstitutiveSpectralData;
use crate::{
    CanonicalCoordinates, Channel, ComplexPlane, ComplexScalar, ExteriorWavevectors,
    algebra::{
        CartesianScalarAlgebra, ComplexJet, Jet, JetStack, ScalarAlgebra, ScalarAlgebraExpRelExt,
    },
    backend::{
        ExteriorContextProvider, ModalSolutionSource, PlaneWaveEntries, PlaneWaveModeCandidate,
        PlaneWaveSolutionSource, PlaneWaveSolutionView, ReconstructLayerModeWaves,
        RetainedIsotropicLayers,
    },
    input::{CanonicalStack, JetMapping},
    material::TensorConstitutiveSpectralFirstLift,
    observable::{
        ConstitutiveSamplingContext, ConstitutiveSamplingError, IsotropicConstitutiveParameters,
        ProjectPlaneWaveModeDeterminant, SampledWeights,
    },
    spatial::ResolvedFieldSampling,
};

use super::{ComplexPlaneMode, QnmCreationError, RawModeDeterminant};

#[derive(Clone, Debug)]
pub struct ComplexPlaneState<'a, J, M, W>
where
    J: Jet,
{
    coordinates: CanonicalCoordinates<J>,
    exterior: ExteriorWavevectors<J>,
    stack: &'a CanonicalStack<M, J>,
    workspace: W,
    channel: Channel,
}

impl<'a, J, M, W> ComplexPlaneState<'a, J, M, W>
where
    J: Jet,
{
    pub(crate) fn new(
        coordinates: CanonicalCoordinates<J>,
        exterior: ExteriorWavevectors<J>,
        stack: &'a CanonicalStack<M, J>,
        workspace: W,
        channel: Channel,
    ) -> Self {
        Self {
            coordinates,
            exterior,
            stack,
            workspace,
            channel,
        }
    }

    pub fn coordinates(&self) -> &CanonicalCoordinates<J> {
        &self.coordinates
    }

    pub fn exterior(&self) -> &ExteriorWavevectors<J> {
        &self.exterior
    }

    pub fn stack(&self) -> &CanonicalStack<M, J> {
        self.stack
    }

    pub fn workspace(&self) -> &W {
        &self.workspace
    }

    /// The channel solved.
    pub fn channel(&self) -> Channel {
        self.channel
    }

    pub fn solution(&self) -> PlaneWaveSolutionView<'_, W::Entries>
    where
        W: PlaneWaveSolutionSource,
    {
        self.workspace.solution()
    }

    pub fn mode(&self) -> Result<ComplexPlaneMode<'_, J, M, W>, QnmCreationError>
    where
        J: ComplexJet
            + ScalarAlgebra
            + ScalarAlgebraExpRelExt
            + TensorConstitutiveSpectralFirstLift<ComplexPlane, M>
            + Clone
            + JetMapping,
        J::RealJet: ScalarAlgebra,
        J::Scalar: ComplexScalar,
        <J::RealJet as Jet>::Scalar: FromPrimitive + One,
        J::Dimension: Dimension,
        W: PlaneWaveSolutionSource
            + ReconstructLayerModeWaves<Algebra = J>
            + RetainedIsotropicLayers<Algebra = J>
            + ModalSolutionSource<Algebra = J, Mode = PlaneWaveModeCandidate<J>>,
        <W::Entries as PlaneWaveEntries>::ExteriorContext: ExteriorContextProvider<Algebra = J>,
    {
        ComplexPlaneMode::new(self)
    }

    pub(crate) fn raw_constitutive_parameters(
        &self,
        sampling: &ResolvedFieldSampling<<J::Scalar as ComplexField>::RealField>,
    ) -> Result<
        SampledWeights<J, IsotropicConstitutiveParameters<J::Stacked>>,
        ConstitutiveSamplingError,
    >
    where
        W: PlaneWaveSolutionSource + RetainedIsotropicLayers<Algebra = J>,
        <W::Entries as PlaneWaveEntries>::ExteriorContext: ExteriorContextProvider<Algebra = J>,
        J: JetStack + Clone,
        J::Dimension: Dimension,
        J::Stacked: CartesianScalarAlgebra,
    {
        let context = ConstitutiveSamplingContext::new(self.workspace());

        context.sample(sampling)
    }

    #[cfg(test)]
    pub(crate) fn raw_constitutive_spectral_first_parameters<E>(
        &self,
        sampling: &ResolvedFieldSampling<<J::Scalar as ComplexField>::RealField>,
    ) -> Result<
        SampledWeights<J, IsotropicConstitutiveSpectralData<J::Stacked>>,
        ConstitutiveSamplingError,
    >
    where
        W: PlaneWaveSolutionSource + RetainedIsotropicLayers<Algebra = J>,
        <W::Entries as PlaneWaveEntries>::ExteriorContext: ExteriorContextProvider<Algebra = J>,
        J: JetStack + Clone,
        J::Dimension: Dimension,
        J::Stacked: CartesianScalarAlgebra,
        J::Scalar: ComplexScalar,
        J: TensorConstitutiveSpectralFirstLift<E, M>,
    {
        let context = ConstitutiveSamplingContext::new(self.workspace());

        context.sample_spectral_first(sampling, self.stack())
    }
}

impl<'a, J, M, W> ComplexPlaneState<'a, J, M, W>
where
    J: Jet,
    W: PlaneWaveSolutionSource,
{
    pub fn determinant(&self) -> RawModeDeterminant<W::Entries>
    where
        W::Entries: ProjectPlaneWaveModeDeterminant,
    {
        self.solution().determinant()
    }
}

impl<M>
    ComplexPlaneState<
        '_,
        crate::ModeJet1<num_complex::Complex64, ndarray::Ix0>,
        M,
        crate::backend::CoupledWorkspace<crate::ModeJet1<num_complex::Complex64, ndarray::Ix0>>,
    >
{
    /// Green residue for a unit tangential source jump at an isolated simple pole.
    ///
    /// Seed the declared spectral coordinate with one and the held coordinate
    /// with zero. Material and exterior jets must contain their complete analytic
    /// spectral derivatives, including dispersion. `order` is reconciled search
    /// evidence on this sheet, supplied by the caller, not inferred from nullity.
    /// Source and observer lie strictly inside finite layers. This optional
    /// analytic basis propagation can fail earlier than driven Scatter4 in thick
    /// evanescent stacks. No adaptive basis switching or zero substitution occurs.
    pub fn coupled_pole_residue(
        &self,
        variable: crate::PoleVariable,
        order: crate::CoupledPoleOrder,
        source: crate::CoupledPolePoint,
        observer: crate::CoupledPolePoint,
    ) -> Result<crate::CoupledPoleResidue, crate::CoupledPoleError> {
        use num_complex::Complex64 as C;
        let k = self.coordinates().vacuum_angular_wavenumber().first()[()];
        let b = self.coordinates().parallel_angular_wavenumber().first()[()];
        let expected = match variable {
            crate::PoleVariable::K0AtFixedBeta => (C::from(1.), C::from(0.)),
            crate::PoleVariable::BetaAtFixedK0 => (C::from(0.), C::from(1.)),
        };
        if (k, b) != expected {
            return Err(crate::CoupledPoleError::InvalidSpectralSeed);
        }
        self.workspace()
            .source_jump_residue(variable, order, source, observer)
    }
}

impl<M>
    ComplexPlaneState<
        '_,
        crate::ModeJet1<num_complex::Complex64, ndarray::Ix0>,
        M,
        crate::backend::CoupledWorkspace<crate::ModeJet1<num_complex::Complex64, ndarray::Ix0>>,
    >
{
    /// Apply a prescribed tangential source jump on the retained analytic sheet.
    ///
    /// Uses the same outgoing bases as `coupled_pole_residue`, without requiring
    /// a pole count or a spectral derivative seed. Returns values only. Both
    /// points must be strictly inside finite layers and distinct. Interfaces,
    /// coincident traces and electric-current/contact conventions are outside
    /// this four-state operation; see `CoupledSourceJumpResponse` for units.
    ///
    /// Relative matching margin must exceed 64*f64::EPSILON. Unusable analytic
    /// bases, nonfinite retained jets and unresolved solves fail explicitly; no
    /// adaptive basis, artificial loss or pole classification is introduced.
    /// Analytic propagation can fail earlier than the driven scattering path in
    /// thick evanescent structures. Caller branch/material assumptions persist.
    pub fn coupled_source_jump_response(
        &self,
        source: crate::CoupledPolePoint,
        observer: crate::CoupledPolePoint,
        jump: [num_complex::Complex64; 4],
    ) -> Result<crate::CoupledSourceJumpResponse, crate::CoupledSourceJumpError> {
        let k0 = self.coordinates().vacuum_angular_wavenumber().value()[()];
        let beta = self.coordinates().parallel_angular_wavenumber().value()[()];
        if [k0, beta]
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(crate::CoupledSourceJumpError::NonFiniteInput);
        }
        let (tangential_state, relative_matching_margin) = self
            .workspace()
            .source_jump_response(source, observer, jump)?;
        Ok(crate::CoupledSourceJumpResponse {
            source,
            observer,
            k0_per_cm: k0,
            beta_per_cm: beta,
            jump,
            tangential_state,
            relative_matching_margin,
        })
    }
}
