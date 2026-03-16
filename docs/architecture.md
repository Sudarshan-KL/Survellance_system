# Architecture Overview

## System Architecture (Logical)
```mermaid
flowchart LR
    A[Raw Inputs\nGeoJSON + COVID Snapshot] --> B[Data Engineering Layer]
    B --> C[Weekly Aggregation + Population Join]
    C --> D[52-Week Generator\nSeasonality + Outbreak Injection]
    D --> E[Facility Distribution Layer]
    E --> F[Detection Engine\nMA + EARS + CUSUM]
    F --> G[Alert Engine\nNormal/Yellow/Orange/Red]
    G --> H[Validated Data Products\nFacility/District/Alerts CSV]
    H --> I[Streamlit Dashboard]
    H --> J[FastAPI Service]
    H --> K[Validation Suite]
```

## Processing Layers
1. Ingestion and Standardization:
   - district normalization
   - schema checks
   - weekly epidemiological format conversion
2. Epidemiological Modeling:
   - disease-specific seasonal curves
   - controlled outbreaks
   - death generation using disease-specific CFR
3. Surveillance Analytics:
   - MA control limits
   - EARS C1 z-score
   - CUSUM accumulation
4. Alerting:
   - threshold/rule fusion
   - cluster-sensitive escalation
5. Delivery:
   - dashboard, API, CSV export

## Data Flow
1. `karnataka_districts_with_population.geojson` + COVID snapshot
2. `run_52week_surveillance.py` generates:
   - `karnataka_surveillance_52w_facility.csv`
   - `karnataka_surveillance_52w_district.csv`
   - `karnataka_surveillance_52w_alerts.csv`
3. `validate_surveillance_outputs.py` validates quality and consistency
4. `app.py` and `api/main.py` serve analytics and reporting

## Scalability Notes
- Replace CSV backend with Postgres/PostGIS for production deployment.
- Containerize dashboard/API separately.
- Add message queue for scheduled refresh and alert fan-out.

