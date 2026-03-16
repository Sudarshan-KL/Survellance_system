# FHIR Mapping Reference (Surveillance Export)

This project uses a pragmatic FHIR-like mapping for interoperability simulation.

## Resource Mappings

1. District / Facility Geo Context
- FHIR Resource: `Location`
- Core fields:
  - `identifier` -> `facility_id` / district code
  - `name` -> district/facility name
  - `position` -> latitude/longitude

2. Disease Case Counts
- FHIR Resource: `Observation`
- Category: `survey` / `vital-signs` equivalent local profile
- Core fields:
  - `subject` -> district/facility reference
  - `effectiveDateTime` -> week start date
  - `code` -> disease concept (`IDSP-*`)
  - `valueQuantity` -> weekly case count

3. Death Counts
- FHIR Resource: `Observation`
- Code: disease-specific mortality indicator
- `valueQuantity` -> weekly deaths

4. Alert Output
- FHIR Resource: `DetectedIssue` (or `Flag`)
- Core fields:
  - `status` -> final
  - `severity` -> normal/low/moderate/high mapped from alert level
  - `detail` -> algorithm triggers

## Notes
- This is a standards-oriented export scaffold, not a strict national profile implementation.
- For production interoperability, bind to official profile constraints and terminology services.

