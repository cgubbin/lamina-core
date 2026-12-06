# Spec Delta

## Purpose

Provide an analytic complex-plane value response to a prescribed tangential source jump for independent modal Green residue validation and downstream continuous source coupling.

## ADDED Requirements

### Requirement: Checked off-pole source response
A retained open coupled state SHALL support a complex tangential jump at a source strictly inside a finite layer and return the tangential field at a distinct supported finite-layer observation point. State ordering, jump sign, coordinate units and input association SHALL be explicit.

#### Scenario: Arbitrary complex jump
- **WHEN** a supported nonsingular state receives a finite complex jump
- **THEN** the returned field obeys the declared upper-minus-lower jump convention, linearity and outgoing exterior conditions.

### Requirement: Preserved analytic sheet and gauge
The response SHALL use the caller's retained constitutive/exterior analytic data and the same analytic representation as the existing coupled residue. It SHALL NOT switch sheets, adapt numerical bases, introduce loss or substitute a modal approximation silently.

#### Scenario: Sample-order independence
- **WHEN** the same analytic neighborhood is sampled along a contour in different orders
- **THEN** the returned responses agree within the declared numerical budget on the supplied sheet.

### Requirement: Numerical unavailability is explicit
Invalid points, nonfinite jumps or propagation, unsupported retained workspaces and unresolved matching SHALL return typed numerical failures with available conditioning evidence. Coincident source/observer points and interface sheets SHALL be refused initially, without assigning an arbitrary trace or material.

#### Scenario: Singular matching
- **WHEN** the matching margin is below its declared eligibility threshold
- **THEN** no finite response or zero substitute is returned and the operation does not classify the failure as a physical pole.

### Requirement: Physical residue consistency
Off-pole responses SHALL agree with independent source-jump references and recover the existing simple-pole residue through near-pole limits and independently refined contour integration, with explicit canonical coordinate conventions. Existing modal residue and normalisation behaviour SHALL remain unchanged.

#### Scenario: Isolated simple pole
- **WHEN** a supported contour encloses one isolated simple pole and no branch/material singularity
- **THEN** its integrated response and shrinking-offset limits agree with the retained coupled residue prediction within documented scaled and absolute tolerances.
