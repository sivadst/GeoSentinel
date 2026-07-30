# Architecture Document

## System Diagram
`UCDP & GDELT` -> `DuckDB (Events)` -> `Feature Builder (Temporal/Lag)` -> `DuckDB (Features)` -> `LightGBM Regressor` -> `DuckDB (Scores)`.
Served simultaneously via `FastAPI` (REST, React-ready) and `Streamlit` (Direct DB access in demo mode).

## ML Methodology
- Target leakage avoided by generating an analytical baseline (`GeoRisk Index` at $t$) and forecasting the explicit $t+1$ value (`next_month_risk_index`).
- SHAP TreeExplainer injected post-training to attribute next-month predicted risk drivers.
- Temporal backtesting: Strict temporal splits (Train: $\le$ 2022, Val: 2023, Test: $\ge$ 2024).

## Fallback Design
All downstream processors gracefully detect missing source datasets, routing into the `demo` namespace if configured or gracefully degrading.
