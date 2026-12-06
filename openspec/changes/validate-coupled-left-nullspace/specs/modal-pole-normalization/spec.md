## ADDED Requirements

### Requirement: Measured coupled null-direction eligibility
Coupled simple-pole factors SHALL qualify the actual left and right matching residuals, not merely the smallest reported singular value. An unusable direction SHALL fail numerically without substituting a regularised or gauge-dependent residue. Existing spectral-order and transversality checks SHALL remain distinct.

#### Scenario: Nearly singular complex decomposition
- **WHEN** a decomposition reports a small singular value but its returned left direction has a large measured matching residual
- **THEN** the direction is not used to construct a finite residue; a checked equivalent null-direction construction succeeds or the operation refuses explicitly.

#### Scenario: One-ULP geometry perturbation
- **WHEN** neighboring floating representations of a supported simple guided slab pole are evaluated
- **THEN** the measured null residuals and independently extracted source-jump residue satisfy the unchanged documented numerical budgets.
