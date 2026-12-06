# Proposal

## Why

C05 needs an analytic off-pole response on the same sheet as the existing core coupled residue, for contour integration and near-pole validation. Source inspection and external compile probes confirm that core0.2.3/current GitHub main expose the residue but keep its matching data private and supply no public arbitrary source-jump response.

## What Changes

- Add one checked value operation on a retained complex-plane coupled state, applying a prescribed tangential jump between distinct supported finite-layer source and observation points.
- Reuse the existing analytic outgoing bases, matching matrix, propagation and numerical algebra; do not expose workspace internals or replace accepted residue/normalisation algorithms.
- Return an owned tangential response with coordinate association and matching-conditioning evidence, with typed numerical refusals.
- Qualify Transfer4/Scatter4 and isotropic reductions against independent source-jump references and the existing simple-pole residue.

## Capabilities

### New Capabilities

- `analytic-coupled-source-response`: checked analytic complex-plane value response to a prescribed tangential source jump, distinct from modal residue evaluation.

### Modified Capabilities

None. Existing modal-pole-normalization and accepted coupled-residue contracts are preserved.

## Impact

lamina-core additive public method/result/error and focused tests/docs. No new dependency, mode discovery, material schema, source grid, physical electric-current convention or release synchronisation framework. Green C05 will consume the operation in its own bounded adapter; default Green/radiation remains mode-independent. This proposal is not implementation approval.
