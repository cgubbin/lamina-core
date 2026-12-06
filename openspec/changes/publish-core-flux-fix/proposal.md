# Proposal

## Why

The accepted directional flux classifier fix is merged at e11cb20 but absent from registry core 0.2.2. The user explicitly requested publication to unblock the radiation candidate.

## What Changes

- Promote core to patch version 0.2.3 with changelog and lock metadata.
- Retain numerical source and pinned units dependency unchanged.
- Validate source/package gates and use the existing reviewed-main tag publisher.

## Capabilities

### New Capabilities

- `core-release`: verified patch publication of the accepted classifier fix.

### Modified Capabilities

None.

## Impact

Isolated core release checkout, metadata-only version PR and v0.2.3 publication. Existing dirty workspace and alpha artifacts remain intact. No Green or Python publication is authorised here.
