from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api.middleware.logging import LoggingMiddleware
from api.middleware.request_id import RequestIDMiddleware
from api.schemas.risk import (
    CountryRiskSummary,
    CountryRiskTimeline,
    RiskExplanation,
    RiskTimelineItem,
)
from src.data.duckdb_manager import DuckDBManager
from src.models.explain import Explainer
from src.utils.country_codes import ISO3_TO_NAME

# Global states
app_state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load resources
    app_state["db"] = DuckDBManager(read_only=True)
    try:
        app_state["explainer"] = Explainer()
    except Exception:
        app_state["explainer"] = None
    yield
    # Clean up
    if "db" in app_state and app_state["db"] is not None:
        app_state["db"].close()

app = FastAPI(title="GeoSentinel API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "https://*.streamlit.app", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(LoggingMiddleware)
app.add_middleware(RequestIDMiddleware)

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}

@app.get("/ready")
def ready():
    if "db" in app_state and app_state["db"] is not None:
        return {"status": "ready"}
    raise HTTPException(status_code=503, detail="Service not ready")

@app.get("/v1/countries", response_model=list[CountryRiskSummary])
def get_countries():
    db = app_state["db"]
    df = db.get_risk_scores()
    if df.empty or 'country_iso3' not in df.columns:
        df = db.get_features()
        if df.empty or 'country_iso3' not in df.columns:
            return []

        df = df.sort_values('year_month').groupby('country_iso3').tail(1)
        res = []
        for _, row in df.iterrows():
            res.append(CountryRiskSummary(
                country_iso3=row['country_iso3'],
                country_name=ISO3_TO_NAME.get(row['country_iso3'], "Unknown"),
                latest_risk_score=row.get('georisk_index', 0.0),
                risk_level="Unknown",
                last_updated=row.get('year_month', '')
            ))
        return res

    df = df.sort_values('year_month').groupby('country_iso3').tail(1)
    res = []
    for _, row in df.iterrows():
        res.append(CountryRiskSummary(
            country_iso3=row['country_iso3'],
            country_name=ISO3_TO_NAME.get(row['country_iso3'], "Unknown"),
            latest_risk_score=row['risk_score'],
            risk_level=row['risk_level'],
            last_updated=row['year_month']
        ))
    return res

@app.get("/v1/countries/{country_iso3}/risk", response_model=CountryRiskTimeline)
def get_country_risk(country_iso3: str):
    if country_iso3 not in ISO3_TO_NAME:
        raise HTTPException(status_code=404, detail="Invalid country_iso3")

    db = app_state["db"]
    df = db.get_risk_scores()

    if df.empty or 'country_iso3' not in df.columns:
        fdf = db.get_features()
        if fdf.empty or 'country_iso3' not in fdf.columns:
            return CountryRiskTimeline(country_iso3=country_iso3, country_name=ISO3_TO_NAME[country_iso3], timeline=[])
        cdf = fdf[fdf['country_iso3'] == country_iso3].tail(24)
        timeline = [
            RiskTimelineItem(year_month=r['year_month'], risk_score=r.get('georisk_index', 0.0), risk_level="Unknown", confidence=0.0)
            for _, r in cdf.iterrows()
        ]
        return CountryRiskTimeline(country_iso3=country_iso3, country_name=ISO3_TO_NAME[country_iso3], timeline=timeline)

    cdf = df[df['country_iso3'] == country_iso3].tail(24)
    timeline = [
        RiskTimelineItem(year_month=r['year_month'], risk_score=r['risk_score'], risk_level=r['risk_level'], confidence=r['confidence'])
        for _, r in cdf.iterrows()
    ]

    return CountryRiskTimeline(
        country_iso3=country_iso3,
        country_name=ISO3_TO_NAME[country_iso3],
        timeline=timeline
    )

@app.get("/v1/countries/{country_iso3}/explain", response_model=RiskExplanation)
def explain_risk(country_iso3: str):
    if country_iso3 not in ISO3_TO_NAME:
        raise HTTPException(status_code=404, detail="Invalid country_iso3")

    explainer = app_state.get("explainer")
    if not explainer:
        explainer = Explainer()

    db = app_state["db"]
    df = db.get_features()
    if df.empty or 'country_iso3' not in df.columns:
        raise HTTPException(status_code=404, detail="No data for country")

    cdf = df[df['country_iso3'] == country_iso3]
    if cdf.empty:
        raise HTTPException(status_code=404, detail="No data for country")

    latest = cdf.iloc[-1]
    top_features = explainer.explain_prediction(latest)

    return RiskExplanation(
        country_iso3=country_iso3,
        year_month=latest['year_month'],
        top_features=top_features
    )

class FeatureInput(BaseModel):
    features: dict

@app.post("/v1/predict")
def predict(input_data: FeatureInput):
    import pandas as pd
    from src.models.predict import RiskPredictor

    predictor = RiskPredictor()
    df = pd.DataFrame([input_data.features])
    res = predictor.predict_risk(df)
    return {"risk_score": float(res['risk_score'].iloc[0]), "risk_level": str(res['risk_level'].iloc[0])}

@app.get("/v1/sources/status")
def get_sources_status():
    db = app_state["db"]
    events = db.get_events()
    if events.empty or 'source' not in events.columns:
        return {"status": "No data"}
    summary = events.groupby("source").size().to_dict()
    return {"status": "LIVE", "records_by_source": summary}

@app.get("/v1/global/movers")
def get_global_movers():
    db = app_state["db"]
    df = db.get_features()
    if df.empty or 'country_iso3' not in df.columns:
        return []
    latest = df.sort_values('year_month').groupby('country_iso3').tail(1).copy()
    if 'risk_index_lag_1' in latest.columns and 'georisk_index' in latest.columns:
        latest['mom_change'] = latest['georisk_index'] - latest['risk_index_lag_1']
    else:
        latest['mom_change'] = 0.0
    movers = latest.sort_values('mom_change', ascending=False).head(5)
    res = []
    for _, row in movers.iterrows():
        res.append({
            "country_iso3": row['country_iso3'],
            "country_name": ISO3_TO_NAME.get(row['country_iso3'], "Unknown"),
            "mom_change": float(row['mom_change'])
        })
    return res
