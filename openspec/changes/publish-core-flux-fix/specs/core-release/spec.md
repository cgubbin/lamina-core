# Spec Delta

## ADDED Requirements

### Requirement: Verified patch release
The release SHALL contain the accepted flux fix with unchanged numerical conventions, use version 0.2.3, preserve pinned release dependencies, and pass source and registry-only archive gates before publication.

#### Scenario: Publish accepted fix
- **WHEN** the user requests the new core publication
- **THEN** a metadata-only reviewed version promotion and matching main tag trigger the established publisher, and registry availability plus artifact identity are recorded.

### Requirement: Preserve active work
The release SHALL be prepared in an isolated checkout and SHALL leave existing dirty development work and accepted alpha evidence intact.

#### Scenario: Existing development checkout
- **WHEN** release promotion begins with an outdated dirty workspace
- **THEN** clean upstream sources are used without resetting, cleaning or committing unrelated workspace files.
