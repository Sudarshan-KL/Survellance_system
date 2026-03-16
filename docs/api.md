# API Documentation

Base URL: `http://localhost:8000`

## Health
- `GET /health`
- Returns service status and high-level row counts.

## Metadata
- `GET /meta`
- Returns available filters:
  - diseases
  - districts
  - facilities
  - alert levels
  - week range

## Surveillance Query
- `GET /surveillance`
- Query params:
  - `disease` (repeatable)
  - `district`
  - `facility` (repeatable)
  - `week_start`
  - `week_end`
  - `limit`

## Alerts Query
- `GET /alerts`
- Query params:
  - `disease` (repeatable)
  - `district`
  - `alert_level` (repeatable)
  - `week_start`
  - `week_end`
  - `limit`

## Weekly P-Form Export
- `GET /export/pform`
- Query params:
  - `week_start`
  - `week_end`
  - `district`
  - `disease` (repeatable)
- Response:
  - JSON with rows containing incidence/attack/CFR and alert level.

