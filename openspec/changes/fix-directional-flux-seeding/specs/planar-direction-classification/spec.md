# Spec Delta

## Purpose

Classify real propagation roots by electromagnetic flux without accidental dependence on one inverse-iteration seed vector.

## ADDED Requirements

### Requirement: Direction classification survives seed orthogonality
Classification SHALL preserve separated forward/backward groups when an individual fixed trial vector is orthogonal to a target eigenspace. Degeneracy within one directional group SHALL remain eligible. The flux metric and outgoing convention SHALL remain unchanged.

#### Scenario: Matched vacuum layer at normal incidence
- **WHEN** Scatter4 evaluates a uniform vacuum layer at normal incidence
- **THEN** forward/backward classification succeeds and reflection/transmission agree with analytic propagation and Transfer4.

### Requirement: Numerical failures remain explicit
Singular or unresolved numerical systems SHALL retain explicit failure semantics. The implementation SHALL NOT add artificial loss, change classification tolerances or replace the existing polynomial/projector formulation to bypass the reproduced defect.

#### Scenario: A genuinely unresolved directional split
- **WHEN** the existing numerical eligibility checks cannot establish a separated split
- **THEN** the solve retains its typed refusal rather than substituting another backend or a guessed direction.

### Requirement: Existing scientific contracts remain covered
The change SHALL retain regression evidence for existing anisotropic, modal, scalar-reduction and thick-stack capabilities and include an independent negative control exposing the original seed failure.

#### Scenario: Fixed seed misses the backward vacuum eigenspace
- **WHEN** the old all-ones seed is applied to the vacuum generator
- **THEN** a regression demonstrates its wrong sign while the revised classifier returns two forward and two backward roots.
