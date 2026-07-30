import pandas as pd

from src.models.predict import RiskPredictor


def test_prediction_bounds():
    predictor = RiskPredictor()

    # Dummy features
    df = pd.DataFrame([{
        "event_count": 10,
        "conflict_event_count": 5,
        "avg_goldstein": -2,
        "avg_tone": -1,
        "total_fatalities": 20
    }])

    res = predictor.predict_risk(df)

    assert "risk_score" in res.columns
    assert "risk_level" in res.columns

    score = res['risk_score'].iloc[0]
    assert 0 <= score <= 100
