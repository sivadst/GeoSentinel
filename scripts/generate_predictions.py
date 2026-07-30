import sys
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

from src.data.duckdb_manager import DuckDBManager
from src.models.predict import RiskPredictor
from src.utils.logger import get_logger

logger = get_logger(__name__)

def run():
    db = DuckDBManager()
    df = db.get_features()
    
    if df.empty:
        logger.warning("No features to predict.")
        return
        
    predictor = RiskPredictor()
    preds = predictor.predict_risk(df)
    
    meta = db.execute_query("SELECT * FROM model_metadata ORDER BY train_date DESC LIMIT 1")
    mv = meta['model_version'].iloc[0] if not meta.empty else "unknown"
    
    preds['model_version'] = mv
    import pandas as pd; preds['computed_at'] = pd.Timestamp.now()
    preds['shap_values'] = "{}"
    
    db.insert_scores(preds[['country_iso3', 'year_month', 'risk_score', 'risk_level', 'confidence', 'model_version', 'shap_values', 'computed_at']])
    logger.info(f"Saved {len(preds)} risk predictions.")

if __name__ == "__main__":
    run()
