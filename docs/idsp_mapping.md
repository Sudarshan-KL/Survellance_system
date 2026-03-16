# IDSP Reporting Mapping

## Disease Codebook

| Disease | Internal Name | IDSP Code | Category |
|---|---|---|---|
| COVID-19 | COVID-19 | IDSP-COV19 | Epidemic-prone |
| Dengue | Dengue | IDSP-DEN | Vector-borne |
| Malaria | Malaria | IDSP-MAL | Vector-borne |
| Diarrhea | Diarrhea | IDSP-DIA | Water/Food-borne |
| ARI | ARI | IDSP-ARI | Respiratory |
| TB | TB | IDSP-TB | Chronic infectious |
| Measles | Measles | IDSP-MEA | Vaccine-preventable |

## P-Form-aligned Weekly Fields

Recommended weekly export schema:
- `epi_week_start`
- `state`
- `district`
- `facility_type`
- `facility_id`
- `disease_code`
- `disease_name`
- `cases`
- `deaths`
- `incidence_rate_per_100k`
- `attack_rate_pct`
- `cfr_pct`
- `alert_level`

## Workflow Alignment
1. Facility-level weekly reporting from PHC/CHC/District Hospital.
2. District-level aggregation and algorithmic outbreak checks.
3. Alert escalation logic with severity tiering.
4. Weekly district summary for IDSP officer review.

