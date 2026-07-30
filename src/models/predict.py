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
            
        if model_path.exists():
            try:
                self.model = joblib.load(model_path)
            except Exception as e:
                logger.warning(f"Failed to load model file at {model_path}: {e}. Fallback predictor active.")
                self.model = None
        else:
            logger.info(f"Model file not found at {model_path}. Fallback predictor active.")
            self.model = None

    def predict_risk(self, features_df: pd.DataFrame) -> pd.DataFrame:
        df = features_df.copy()

        # Ensure all feature columns exist
        for col in FEATURE_COLS:
            if col not in df.columns:
                df[col] = 0.0

        X = df[FEATURE_COLS].fillna(0)

        if self.model is not None:
            try:
                preds = self.model.predict(X)
            except Exception as e:
                logger.warning(f"Model prediction error: {e}. Using fallback calculation.")
                preds = self._fallback_predict(df)
        else:
            preds = self._fallback_predict(df)

        preds = np.clip(preds, 0, 100)
        df['risk_score'] = preds

        bins = [-1, 25, 50, 75, 100]
        labels = ["Low", "Medium", "High", "Critical"]
        df['risk_level'] = pd.cut(df['risk_score'], bins=bins, labels=labels).astype(str)

        mae = 8.0
        df['confidence'] = np.maximum(0, 1 - (mae / np.maximum(df['risk_score'], 1)))

        return df

    def _fallback_predict(self, df: pd.DataFrame) -> np.ndarray:
        if 'georisk_index' in df.columns and not df['georisk_index'].isna().all():
            return df['georisk_index'].fillna(10.0).values
        if 'risk_index_lag_1' in df.columns and not df['risk_index_lag_1'].isna().all():
            return df['risk_index_lag_1'].fillna(10.0).values
        
        # Simple weighted proxy
        events = df.get('event_count', pd.Series(0, index=df.index))
        conflicts = df.get('conflict_event_count', pd.Series(0, index=df.index))
        fatalities = df.get('total_fatalities', pd.Series(0, index=df.index))
        score = 5.0 + (events * 0.5) + (conflicts * 2.0) + (fatalities * 1.5)
        return np.clip(score.values, 0, 100)

if __name__ == "__main__":
    pass
