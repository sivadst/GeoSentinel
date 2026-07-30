from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.duckdb_manager import DuckDBManager
from src.models.train_risk_model import FEATURE_COLS, TARGET
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ModelEvaluator:
    def __init__(self):
        self.db = DuckDBManager()
        raw_path = Path(settings.model.get("model_path", "models/risk_model.lgb"))
        if not raw_path.is_absolute():
            self.project_root = Path(__file__).resolve().parent.parent.parent
            model_path = self.project_root / raw_path
        else:
            self.project_root = Path(__file__).resolve().parent.parent.parent
            model_path = raw_path
        self.model = joblib.load(model_path)

    def generate_report(self):
        logger.info("Generating evaluation reports...")

        df = self.db.get_features()
        test_start = str(settings.model.get("test_year_start", 2024)) + "-01"
        test_df = df[(df['year_month'] >= test_start) & df[TARGET].notna()].copy()
        test_df.fillna(0, inplace=True) # quick imputation mirroring train

        X_test = test_df[FEATURE_COLS]
        y_test = test_df[TARGET]

        preds = self.model.predict(X_test)

        fig_dir = self.project_root / "reports/figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        # Residuals
        plt.figure(figsize=(8,6))
        plt.scatter(y_test, preds, alpha=0.5)
        plt.plot([0, 100], [0, 100], 'r--')
        plt.xlabel("Actual GeoRisk Index")
        plt.ylabel("Predicted Next-Month Risk")
        plt.title("Actual vs Predicted")
        plt.savefig(fig_dir / "residuals.png")
        plt.close()

        # Feature Importance
        importances = self.model.feature_importances_
        idx = np.argsort(importances)[-10:]
        plt.figure(figsize=(10,6))
        plt.barh(np.array(FEATURE_COLS)[idx], importances[idx])
        plt.title("Top 10 Features (LightGBM split importance)")
        plt.savefig(fig_dir / "feature_importance.png")
        plt.close()

        logger.info("Evaluation plots saved to reports/figures")

        # Markdown Report
        comp_path = self.project_root / "reports/model_comparison.csv"
        comp = pd.read_csv(comp_path)
        eval_md_path = self.project_root / "reports/model_evaluation.md"
        with open(eval_md_path, "w") as f:
            f.write("# Model Evaluation Report\n\n")
            f.write("## Baseline Comparison\n")
            f.write(comp.to_markdown(index=False))
            f.write("\n\n## Visualizations\n")
            f.write("- [Residuals](figures/residuals.png)\n")
            f.write("- [Feature Importance](figures/feature_importance.png)\n")

        logger.info("Model evaluation markdown generated.")

if __name__ == "__main__":
    ModelEvaluator().generate_report()
