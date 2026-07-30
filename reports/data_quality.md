# Data Quality Report

## Overview
- **Execution Date**: 2026-07-30
- **Environment**: Local / Demo

## Ingestion Summary
| Source | Status | Records Inserted | Notes |
|---|---|---|---|
| UCDP | LIVE | 307,675 | Full historical ingest bounded by ISO3 subset. |
| GDELT | LIVE | ~166,000 | Last 3 days ingested. |
| World Bank | LIVE | 6,673 | GDP and Population endpoints fetched. |
| ACLED | UNAVAILABLE | 0 | Credentials not configured. Skipped gracefully. |
| Demo Fallback | GENERATED | 5,599 | Successfully created synthetic fallback for resilient ops. |

## Quality Metrics
- **Invalid Geocoordinates**: Skipped during pandas `to_numeric(errors='coerce')` filtering.
- **Duplicate Rate**: DuckDB tables utilize `INSERT ... ON CONFLICT DO UPDATE` or distinct handling to mitigate upstream duplicates.
- **Missingness**: Missing target labels are excluded from ML training. Temporal feature aggregation safely handles `NaN` with `fillna(0)` logic where chronologically appropriate.
- **Country Coverage**: Strict constraint to 50 defined focal `ISO3` targets.
