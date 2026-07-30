
from pydantic import BaseModel, Field


class CountryRiskSummary(BaseModel):
    country_iso3: str
    country_name: str
    latest_risk_score: float = Field(..., ge=0, le=100)
    risk_level: str
    last_updated: str

class RiskTimelineItem(BaseModel):
    year_month: str
    risk_score: float
    risk_level: str
    confidence: float

class CountryRiskTimeline(BaseModel):
    country_iso3: str
    country_name: str
    timeline: list[RiskTimelineItem]

class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap: float

class RiskExplanation(BaseModel):
    country_iso3: str
    year_month: str
    top_features: list[FeatureContribution]
