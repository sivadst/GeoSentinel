from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src.data.duckdb_manager import DuckDBManager
from src.models.train_risk_model import FEATURE_COLS
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class Explainer:
    def __init__(self):
        raw_path = Path(settings.model.get("model_path", "models/risk_model.lgb"))
        if not raw_path.is_absolute():
            project_root = Path(__file__).resolve().parent.parent.parent
            model_path = project_root / raw_path
        else:
            model_path = raw_path
        self.model = joblib.load(model_path)
        self.db = DuckDBManager()
        self.explainer = None
        self.init_explainer()

    def init_explainer(self):
        df = self.db.get_features()
        train_end = str(settings.model.get("train_year_end", 2022)) + "-12"
        train_df = df[df['year_month'] <= train_end].dropna(subset=['next_month_risk_index']).copy()
        train_df.fillna(0, inplace=True)

        # Use a sample to build the explainer efficiently

        self.explainer = shap.TreeExplainer(self.model)
        logger.info("SHAP TreeExplainer initialized.")

    def generate_summary(self):
        df = self.db.get_features()
        # Evaluate SHAP on recent data
        recent = df[df['year_month'] >= '2024-01'].copy()
        recent.fillna(0, inplace=True)

        X_eval = recent[FEATURE_COLS].sample(n=min(500, len(recent)), random_state=42)
        shap_values = self.explainer(X_eval)

        plt.figure(figsize=(10,6))
        shap.summary_plot(shap_values, X_eval, show=False)

        project_root = Path(__file__).resolve().parent.parent.parent
        fig_path = project_root / "reports/figures/shap_summary.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, bbox_inches='tight')
        plt.close()
        logger.info("SHAP summary plot saved.")

    def explain_prediction(self, features: pd.Series) -> list[dict]:
        df = pd.DataFrame([features])
        shap_vals = self.explainer(df[FEATURE_COLS])

        # Extract base value and values
        values = shap_vals.values[0]

        explanation = []
        for i, col in enumerate(FEATURE_COLS):
            explanation.append({
                "feature": col,
                "value": float(features[col]),
                "shap": float(values[i])
            })

        # Sort by magnitude of SHAP contribution
        explanation.sort(key=lambda x: abs(float(str(x["shap"]))), reverse=True)
        return explanation[:5]

if __name__ == "__main__":
    exp = Explainer()
    exp.generate_summary()
