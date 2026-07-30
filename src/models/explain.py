from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Safe import of SHAP (handles cases where DLL loading is blocked by system policies)
try:
    import shap
    SHAP_AVAILABLE = True
except Exception as e:
    shap = None
    SHAP_AVAILABLE = False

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
        
        if model_path.exists():
            self.model = joblib.load(model_path)
        else:
            self.model = None
            
        self.db = DuckDBManager()
        self.explainer = None
        if SHAP_AVAILABLE and self.model is not None:
            self.init_explainer()
        else:
            logger.warning("SHAP not available or model missing. Fallback feature contribution mode active.")

    def init_explainer(self):
        try:
            self.explainer = shap.TreeExplainer(self.model)
            logger.info("SHAP TreeExplainer initialized.")
        except Exception as e:
            logger.warning(f"Failed to initialize SHAP TreeExplainer: {e}. Using fallback mode.")
            self.explainer = None

    def generate_summary(self):
        if not SHAP_AVAILABLE or self.explainer is None:
            logger.warning("Skipping SHAP summary plot generation (SHAP unavailable).")
            return
            
        df = self.db.get_features()
        recent = df[df['year_month'] >= '2024-01'].copy()
        recent.fillna(0, inplace=True)

        X_eval = recent[FEATURE_COLS].sample(n=min(500, len(recent)), random_state=42)
        shap_values = self.explainer(X_eval)

        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_eval, show=False)

        project_root = Path(__file__).resolve().parent.parent.parent
        fig_path = project_root / "reports/figures/shap_summary.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, bbox_inches='tight')
        plt.close()
        logger.info("SHAP summary plot saved.")

    def explain_prediction(self, features: pd.Series) -> list[dict]:
        df = pd.DataFrame([features])
        df_cols = [c for c in FEATURE_COLS if c in df.columns]
        
        if SHAP_AVAILABLE and self.explainer is not None:
            try:
                shap_vals = self.explainer(df[FEATURE_COLS])
                values = shap_vals.values[0]
                explanation = []
                for i, col in enumerate(FEATURE_COLS):
                    explanation.append({
                        "feature": col,
                        "value": float(features.get(col, 0.0)),
                        "shap": float(values[i])
                    })
                explanation.sort(key=lambda x: abs(x["shap"]), reverse=True)
                return explanation[:5]
            except Exception as e:
                logger.warning(f"SHAP explanation failed: {e}. Falling back to feature contribution heuristic.")

        # Fallback explanation logic using feature importances / raw values
        explanation = []
        importances = getattr(self.model, 'feature_importances_', np.ones(len(FEATURE_COLS)))
        total_imp = sum(importances) if sum(importances) > 0 else 1.0
        
        for i, col in enumerate(FEATURE_COLS):
            val = float(features.get(col, 0.0))
            imp = importances[i] / total_imp if i < len(importances) else 0.1
            # Approximate contribution score
            contrib = val * imp
            explanation.append({
                "feature": col,
                "value": val,
                "shap": float(contrib)
            })

        explanation.sort(key=lambda x: abs(x["shap"]), reverse=True)
        return explanation[:5]

if __name__ == "__main__":
    exp = Explainer()
    exp.generate_summary()
