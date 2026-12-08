# Proposal

## Why

Two-sided continuous modal reconstruction combines independently evaluated electric and magnetic vectors. The public core container currently exposes inspection and a common-vector map but no owned pair construction, preventing that composition without depending on closure evaluation order.

## What Changes

- Add `ElectromagneticFields::from_parts(electric, magnetic)` as a pure owned value-container constructor.
- Document caller responsibility for compatible sampling shapes and electromagnetic units.
- Publish the additive API as core 0.2.6 through existing qualification gates.

## Capabilities

### New Capabilities

- `owned-electromagnetic-fields`: construct and inspect an owned electric/magnetic vector pair.

### Modified Capabilities

None. Numerical evaluators and field conventions remain unchanged.

## Impact

Only the field-container implementation and release metadata. No dependency, Maxwell operator, sampling, normalisation or performance change to existing evaluation. This prerequisite supports the authorised `qualify-weakly-leaky-modal-field-recovery` correction in mode; it does not itself qualify new fields.
