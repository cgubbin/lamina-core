# Coupled directional eigensolve

## Purpose

Recover qualified directional propagation roots when the numerical decomposition stagnates, while preserving the physical Maxwell operator and existing conditioning safeguards.

## ADDED Requirements

### Requirement: Algebraically equivalent recovery
A failed numerical directional eigensolve SHALL permit a bounded retry using an equivalent matrix representation with an explicit inverse root transformation. It SHALL NOT change physical coordinates, materials, interfaces, exterior sheets or the characteristic's scientific conventions.

#### Scenario: Rotated rotated dielectric film
- **WHEN** the numerical decomposition stagnates at a supported isolated rotated dielectric modal point with separated directional subspaces
- **THEN** a qualified recovery supplies roots of the original generator or returns an explicit numerical failure without classifying stagnation itself as physical defectivity

### Requirement: Preserved safeguards and successful path
Directional eigensolves converging within the documented initial iteration budget SHALL retain their original results. Recovered roots SHALL pass existing directional flux, factorisation and projector checks; nonfinite, unresolved or ill-conditioned recovery SHALL remain a failure.

#### Scenario: Unusable recovery
- **WHEN** an equivalent retry does not produce qualified roots
- **THEN** reconstruction fails explicitly without relaxing tolerances or substituting a different physical problem

### Requirement: Independent field qualification
Qualification SHALL include captured failing matrices, independently computed roots, all supplied rotated-dielectric field cases and physical interface conditions. The corrected path SHALL preserve isotropic/separable reductions and supported transfer/scattering agreement under matched gauge and conditioning.

#### Scenario: Previously failing fundamental
- **WHEN** the 0.6um 60-degree rotated dielectric fundamental is reconstructed at its original accepted point
- **THEN** full-vector fields satisfy the documented physical reference tolerances without moving the root or truncating the structure
