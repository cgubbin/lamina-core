## ADDED Requirements

### Requirement: Owned electric and magnetic vector pairs
Core SHALL allow construction of an owned `ElectromagneticFields<V>` from independently supplied electric and magnetic vectors, preserving both values without conversion or normalisation. The constructor SHALL document that units, sampling compatibility and physical correctness remain caller responsibilities.

#### Scenario: Compose reconstructed vectors
- **WHEN** a continuous reconstruction supplies electric and magnetic vectors
- **THEN** the owned container exposes those supplied vectors unchanged through its existing accessors and consuming decomposition

#### Scenario: Existing numerical evaluation
- **WHEN** existing core field evaluation is used
- **THEN** its numerical algorithms, conventions and normalisation remain unchanged
