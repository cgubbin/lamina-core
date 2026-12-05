//! Public regression: matched homogeneous layers have separated forward and
//! backward subspaces even when each direction is polarisation-degenerate.
use lamina_core::{
    Channel, CoordinateInput, Coordinates, InPlaneCoordinate, IncidentSide, MaterialStack,
    ProjectJonesAmplitudes, RealAxisEvaluator, ScalarAlgebra, Scatter4, SpectralCoordinate, Stack,
    Transfer4,
    material::Constant,
    units::{InverseLengthUnit, Length},
};
use ndarray::arr0;
use num_complex::Complex64 as C;

#[test]
fn scatter4_classifies_normal_incidence_matched_layers() {
    for (epsilon, mu) in [(1., 1.), (4., 4.), (2.25, 1.)] {
        let material = Constant::new(epsilon, mu);
        let stack: MaterialStack<C> = Stack::from_materials(material, material)
            .material_layer(material, Length::micrometres(0.1))
            .finalise();
        let k0 = 2. * std::f64::consts::PI / 1.55e-4;
        let system = Coordinates::new(
            SpectralCoordinate::VacuumAngularWavenumber(InverseLengthUnit::PerCentimetre),
            InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
        );
        macro_rules! entries {
            ($backend:expr) => {{
                let input = CoordinateInput::intrinsic(system, arr0(k0), arr0(0.)).unwrap();
                let response = RealAxisEvaluator::new($backend)
                    .evaluate(input, &stack, Channel::Coupled)
                    .unwrap_or_else(|e| panic!("epsilon={epsilon}, mu={mu}: {e:?}"));
                let solution = response.solution();
                let j = solution
                    .entries()
                    .project_jones_amplitudes(solution.context(), IncidentSide::Left);
                std::array::from_fn::<_, 8, _>(|i| {
                    if i < 4 {
                        j.reflection(i / 2, i % 2).unwrap().value()[()]
                    } else {
                        j.transmission((i - 4) / 2, (i - 4) % 2).unwrap().value()[()]
                    }
                })
            }};
        }
        let transfer = entries!(Transfer4::new());
        let scatter = entries!(Scatter4::new());
        let expected = (C::i() * k0 * (epsilon * mu).sqrt() * 1e-5).exp();
        for i in 0..8 {
            let target = if i == 4 || i == 7 {
                expected
            } else {
                C::new(0., 0.)
            };
            assert!((transfer[i] - target).norm() < 1e-12);
            assert!(
                (scatter[i] - target).norm() < 1e-12,
                "epsilon={epsilon}, mu={mu}, entry={i}"
            );
        }
    }
}

#[test]
#[ignore = "manual same-host before/after timing; not a scientific acceptance test"]
fn directional_flux_driven_workload_timing() {
    let material = Constant::new(2.25, 1.0);
    let stack: MaterialStack<C> = Stack::from_materials(material, material)
        .material_layer(material, Length::micrometres(0.1))
        .finalise();
    let k0 = 2. * std::f64::consts::PI / 1.55e-4;
    let system = Coordinates::new(
        SpectralCoordinate::VacuumAngularWavenumber(InverseLengthUnit::PerCentimetre),
        InPlaneCoordinate::ParallelAngularWavenumber(InverseLengthUnit::PerCentimetre),
    );
    let evaluate = || {
        let input = CoordinateInput::intrinsic(system, arr0(k0), arr0(0.3 * k0)).unwrap();
        let result = RealAxisEvaluator::new(Scatter4::new())
            .evaluate(input, &stack, Channel::Coupled)
            .unwrap();
        std::hint::black_box(result);
    };
    for _ in 0..32 {
        evaluate();
    }
    let mut times = Vec::new();
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..1000 {
            evaluate();
        }
        times.push(started.elapsed().as_secs_f64());
    }
    println!("1000 eligible oblique Scatter4 driven evaluations, seconds: {times:?}");
}
