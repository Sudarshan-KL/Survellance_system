# Karnataka IDSP Public Health Surveillance System

Production-oriented surveillance stack for district and facility-level monitoring aligned to India's Integrated Disease Surveillance Programme (IDSP).

## Scope
- Karnataka district geospatial base (30 districts) with population.
- 52-week surveillance generation across 7 priority diseases.
- Facility-level reporting structure (`PHC1`, `PHC2`, `CHC`, `District Hospital`).
- Outbreak detection with:
  - Moving Average control limits
  - EARS C1
  - CUSUM
- Multi-level alerts (`Normal`, `Yellow`, `Orange`, `Red`).
- Streamlit dashboard with maps, trends, alert panel, and export.
- Validation suite for structure, epidemiology, detector logic, and metrics.
- FastAPI service for programmatic consumption.

## Repository Layout
- `surveillance/`
  - `data_engineering.py`: ingestion, cleaning, weekly transforms
  - `historical_surveillance.py`: 52-week synthetic/history generation and outbreak injection
  - `detection.py`: MA, EARS C1, CUSUM
  - `alerts.py`: alert-level classification and cluster signals
  - `metrics.py`: incidence/attack/CFR metrics
  - `fhir_export.py`: FHIR-like export utilities
  - `idsp_codes.py`: disease code mappings for reporting
- `run_52week_surveillance.py`: main generation pipeline
- `validate_surveillance_outputs.py`: validation suite
- `app.py`: Streamlit dashboard
- `api/main.py`: FastAPI endpoints
- `docs/`: architecture, API, standards mappings
- `tests/`: unit/integration tests

## Quickstart
```bash
cd "c:\Users\rajku\Downloads\Survellance_system"
python -m pip install -r requirements.txt
```

Generate 52-week outputs:
```bash
python run_52week_surveillance.py --covid-file district_level_latest.csv
```

Run validation:
```bash
python validate_surveillance_outputs.py
```

Launch dashboard:
```bash
streamlit run app.py
```

Run API:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Run tests:
```bash
pytest -q
```

## Data Contracts
- `karnataka_surveillance_52w_facility.csv`:
  - `week | district | facility | disease | cases | deaths`
  - Expected rows: `30 * 4 * 7 * 52 = 43,680`
- `karnataka_surveillance_52w_district.csv`:
  - `week | district | disease | cases | deaths`
- `karnataka_surveillance_52w_alerts.csv`:
  - detector outputs + `alert_level`

## IDSP Alignment
- Weekly district workflow aligned with PHC/CHC aggregation.
- P-form-like export supported in dashboard and API.
- Disease code mapping included (`docs/idsp_mapping.md` and `surveillance/idsp_codes.py`).

## Non-functional Considerations
- Deterministic generation with seed control.
- Input and schema validation guards.
- Reproducible dependency pinning.
- Modular analytics components for maintainability and extensibility.

