from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.train_risk_model import FEATURE_COLS
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class RiskPredictor:
    def __init__(self):
        raw_path = Path(settings.model.get("model_path", "models/risk_model.lgb"))
        if not raw_path.is_absolute():
            project_root = Path(__file__).resolve().parent.parent.parent
            model_path = project_root / raw_path
        else:
            model_path = raw_path
        self.model = joblib.load(model_path)

    def predict_risk(self, features_df: pd.DataFrame) -> pd.DataFrame:
        df = features_df.copy()

        # Ensure all feature columns exist
        for col in FEATURE_COLS:
            if col not in df.columns:
                df[col] = 0

        X = df[FEATURE_COLS].fillna(0)

        preds = self.model.predict(X)

        # Clip
        preds = np.clip(preds, 0, 100)
        df['risk_score'] = preds

        # Bins
        bins = [-1, 25, 50, 75, 100]
        labels = ["Low", "Medium", "High", "Critical"]
        df['risk_level'] = pd.cut(df['risk_score'], bins=bins, labels=labels)

        # Simple Confidence based on expected MAE (assumed around 8)
        mae = 8.0
        df['confidence'] = np.maximum(0, 1 - (mae / np.maximum(df['risk_score'], 1)))

        return df

if __name__ == "__main__":
    pass
