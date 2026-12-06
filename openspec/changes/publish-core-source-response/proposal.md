# Proposal

## Why

Accepted core PR41 supplies the analytic off-pole source response required by Green C05, but it is absent from published0.2.3. The user explicitly authorises its bounded additive release.

## What Changes

- Promote core to0.2.4 through its established patch-version/tag publisher policy.
- Retain accepted numerical/API source and pinned units unchanged.
- Verify source/archive/compiler gates, registry artifact and publisher provenance.

## Capabilities

No spec-level behaviour changes: the accepted source-response contract is unchanged. This metadata/publication record opts out of delta specs.

## Impact

Core version/lock/changelog/evidence metadata and established publishing workflows only. Green's dependency update is tracked under the existing C05 change. Preserve core0.2.3/Greenalpha3 as the public consumer baseline until a separate Green release.
