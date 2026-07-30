<p align="center">
  <h1 align="center">🌍 GeoSentinel</h1>
  <p align="center">
    <strong>Global Geopolitical Risk Intelligence & Forecasting Platform</strong>
  </p>
  <p align="center">
    <a href="https://github.com/sivadst/GeoSentinel/actions/workflows/ci.yml"><img src="https://github.com/sivadst/GeoSentinel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/python-3.11+-blue?logo=python&logoColor=white" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT">
    <img src="https://img.shields.io/badge/ML-LightGBM-orange?logo=data:image/svg+xml;base64," alt="LightGBM">
    <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
    <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
    <img src="https://img.shields.io/badge/data-DuckDB-FFC107?logo=duckdb&logoColor=black" alt="DuckDB">
  </p>
</p>

---

**GeoSentinel** is a production-grade ML platform that monitors global geopolitical risk by ingesting real-world conflict and event data from multiple sources, engineering time-series features, training an interpretable machine learning model to produce country-level risk scores, and serving results through a FastAPI REST backend and a polished Streamlit analytics dashboard.

> **Built for portfolio demonstration** — showcases end-to-end ML engineering: data ingestion → feature engineering → model training → evaluation → explainability → API serving → interactive UI → CI/CD → Docker deployment.

---

## ⚡ Key Capabilities

| Capability | Description |
|---|---|
| 🧠 **Explainable ML Forecasts** | LightGBM + SHAP to forecast next-month country instability with transparent feature contributions |
| 📊 **Deterministic GeoRisk Index** | Analytical 0–100 current risk score based on conflict intensity, media tone, fatalities, and momentum |
| 🔗 **Multi-Source Data Engineering** | Integrates UCDP armed conflict, GDELT 2.0 events, ACLED, and World Bank indicators |
| 🦆 **DuckDB Analytics Layer** | Embedded analytical database with upsert support for all data tables |
| 🛡️ **Resilient Architecture** | Automatic fallback to demo data if external sources fail — zero downtime |
| 🚀 **Modern Serving Stack** | FastAPI + Streamlit with structured logging, request tracing, and Pydantic schemas |
| 🔬 **Model Explainability** | SHAP waterfall analysis for any country prediction |
| 📈 **MLflow Experiment Tracking** | Full hyperparameter, metric, and artifact tracking |
| 🐳 **Docker-Ready** | Single-command containerized deployment |
| ✅ **CI/CD Pipeline** | GitHub Actions with pytest, ruff, and mypy checks |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                             │
│   GDELT 2.0  │  UCDP  │  ACLED  │  World Bank  │  Demo Data   │
└──────┬───────┴────┬────┴────┬────┴──────┬───────┴──────┬───────┘
       │            │         │           │              │
       ▼            ▼         ▼           ▼              ▼
┌─────────────────────────────────────────────────────────────────┐
│                   DATA INGESTION LAYER                          │
│            src/data/*_ingestor.py → DuckDBManager               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                 FEATURE ENGINEERING                             │
│     src/features/build_features.py → country_month_features     │
│   Event counts • Conflict ratios • Tone • Momentum • Lags      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                   ML PIPELINE                                   │
│  train_risk_model.py → predict.py → explain.py → evaluate.py   │
│     LightGBM │ SHAP │ MLflow │ Cross-validation │ Metrics      │
└──────────────┬──────────────────────────┬───────────────────────┘
               │                          │
               ▼                          ▼
┌──────────────────────┐    ┌─────────────────────────────────────┐
│    FastAPI Backend    │    │       Streamlit Dashboard           │
│   api/main.py        │    │   app/Home.py + 5 pages             │
│  /v1/countries       │    │  Global Risk Map │ Country Drill    │
│  /v1/predict         │    │  Event Explorer  │ Model Lab        │
│  /v1/explain         │    │  Data Sources    │ About            │
└──────────────────────┘    └─────────────────────────────────────┘
```

---

## 📂 Project Structure

```
GeoSentinel/
├── .github/
│   └── workflows/
│       └── ci.yml                  # GitHub Actions CI pipeline
├── api/
│   ├── __init__.py
│   ├── main.py                     # FastAPI app with 8 endpoints
│   ├── middleware/
│   │   ├── logging.py              # Structured request logging
│   │   └── request_id.py           # Request ID tracing
│   └── schemas/
│       └── risk.py                 # Pydantic response models
├── app/
│   ├── .streamlit/
│   │   └── config.toml             # Streamlit theme config
│   ├── Home.py                     # Main dashboard with risk map
│   └── pages/
│       ├── 1_Country_Drilldown.py  # Per-country risk analysis
│       ├── 2_Event_Explorer.py     # Event data browser
│       ├── 3_Model_Lab.py          # Interactive ML playground
│       ├── 4_Data_Sources.py       # Data source status monitor
│       └── 5_About.py              # Project information
├── configs/
│   └── config.yaml                 # Global settings & thresholds
├── data/
│   ├── raw/                        # Raw ingested data (gitignored)
│   ├── interim/                    # Intermediate transforms (gitignored)
│   ├── processed/                  # DuckDB database (gitignored)
│   └── samples/                    # Demo parquet files (gitignored)
├── docs/
│   ├── architecture.md             # System architecture documentation
│   ├── data_card.md                # Dataset documentation
│   └── model_card.md               # ML model documentation
├── models/                         # Serialized ML artifacts (gitignored)
├── reports/
│   ├── data_quality.md             # Data quality analysis
│   ├── model_comparison.csv        # Model comparison metrics
│   ├── model_evaluation.md         # Evaluation results
│   └── figures/                    # Generated plots (gitignored)
├── scripts/
│   ├── generate_demo_data.py       # Synthetic data generation
│   └── generate_predictions.py     # Batch prediction runner
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── acled_ingestor.py       # ACLED conflict data ingestion
│   │   ├── duckdb_manager.py       # DuckDB storage layer
│   │   ├── gdelt_ingestor.py       # GDELT 2.0 event ingestion
│   │   ├── ucdp_ingestor.py        # UCDP conflict data ingestion
│   │   └── worldbank_ingestor.py   # World Bank indicator ingestion
│   ├── evaluation/
│   │   └── evaluate.py             # Model evaluation & metrics
│   ├── features/
│   │   └── build_features.py       # Feature engineering pipeline
│   ├── models/
│   │   ├── explain.py              # SHAP explainability
│   │   ├── predict.py              # Risk prediction & scoring
│   │   └── train_risk_model.py     # LightGBM training with MLflow
│   └── utils/
│       ├── config.py               # YAML settings loader
│       ├── country_codes.py        # ISO3 country code mapping
│       └── logger.py               # Structured JSON logging
├── tests/
│   ├── integration/
│   │   └── test_api.py             # FastAPI endpoint tests
│   └── unit/
│       ├── test_features.py        # Feature engineering tests
│       └── test_predict.py         # Prediction scoring tests
├── .dockerignore
├── .env.example                    # Environment variable template
├── .gitignore
├── Dockerfile                      # Container build specification
├── LICENSE                         # MIT License
├── Makefile                        # Developer workflow automation
├── README.md                       # ← You are here
├── SECURITY.md                     # Security policy
├── docker-compose.yml              # Multi-service orchestration
├── pyproject.toml                  # Package config & tool settings
├── render.yaml                     # Render.com deployment config
└── requirements.txt                # Pinned Python dependencies
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.11+** (3.13 recommended)
- **Git**
- **Docker** (optional, for containerized deployment)

### Installation

```bash
# Clone the repository
git clone https://github.com/sivadst/GeoSentinel.git
cd GeoSentinel

# Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### Quick Start (Demo Mode)

```bash
# 1. Generate synthetic demo data
python scripts/generate_demo_data.py

# 2. Build features from demo events
python src/features/build_features.py

# 3. Train the risk model
python src/models/train_risk_model.py

# 4. Evaluate model performance
python src/evaluation/evaluate.py

# 5. Generate predictions
python scripts/generate_predictions.py

# 6. Start FastAPI backend (Terminal 1)
uvicorn api.main:app --reload --port 8000

# 7. Start Streamlit dashboard (Terminal 2)
streamlit run app/Home.py
```

Or use the **Makefile** shortcuts:

```bash
make setup      # Install dependencies
make demo       # Generate demo data
make train      # Train model
make evaluate   # Evaluate model
make api        # Start FastAPI on port 8000
make app        # Start Streamlit on port 8501
```

### Docker Deployment

```bash
docker compose up --build
```

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/ready` | Readiness probe |
| `GET` | `/v1/countries` | All countries with latest risk scores |
| `GET` | `/v1/countries/{iso3}/risk` | Risk timeline for a country |
| `GET` | `/v1/countries/{iso3}/explain` | SHAP explanation for a country |
| `POST` | `/v1/predict` | Single prediction from feature dict |
| `GET` | `/v1/sources/status` | Data source ingestion status |
| `GET` | `/v1/global/movers` | Top 5 risk-increasing countries |

**Interactive docs**: `http://localhost:8000/docs`

---

## 🧪 Testing & Quality

```bash
# Run all tests
python -m pytest -v

# Lint with ruff
ruff check .

# Type check
mypy src api

# Test coverage
python -m pytest --cov=src --cov=api
```

---

## 📊 Model Details

| Property | Value |
|----------|-------|
| **Algorithm** | LightGBM (Gradient Boosting) |
| **Target** | `georisk_index` (0–100 composite risk score) |
| **Features** | 15 country-month engineered features |
| **Explainability** | SHAP TreeExplainer |
| **Tracking** | MLflow experiment logging |
| **Validation** | Time-based train/test split |

See [docs/model_card.md](docs/model_card.md) for full model documentation.

---

## 📡 Data Sources

| Source | Type | Coverage |
|--------|------|----------|
| **UCDP** | Armed conflict events | Global, 1989–present |
| **GDELT 2.0** | Media-monitored events | Global, real-time |
| **ACLED** | Conflict & protest events | Global, 1997–present |
| **World Bank** | Socioeconomic indicators | Global, annual |
| **Demo Generator** | Synthetic fallback data | 30 countries, 2022–2024 |

See [docs/data_card.md](docs/data_card.md) for data documentation.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Language** | Python 3.11+ |
| **ML Framework** | LightGBM, scikit-learn |
| **Explainability** | SHAP |
| **Experiment Tracking** | MLflow |
| **Data Storage** | DuckDB, Apache Parquet |
| **API** | FastAPI, Pydantic, Uvicorn |
| **Dashboard** | Streamlit |
| **Containerization** | Docker, Docker Compose |
| **CI/CD** | GitHub Actions |
| **Linting** | Ruff |
| **Type Checking** | mypy |
| **Testing** | pytest |
| **Deployment** | Render.com |

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🔒 Security

Please see [SECURITY.md](SECURITY.md) for vulnerability reporting guidelines.

---

<p align="center">
  <sub>Built with ❤️ for demonstrating production ML engineering practices</sub>
</p>
