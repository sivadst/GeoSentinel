import json
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
import optuna
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.duckdb_manager import DuckDBManager
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Safe import of LightGBM (handles cases where DLL loading is blocked by system policies)
try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except (ImportError, OSError) as e:
    logger.warning(f"LightGBM DLL load failed ({e}). Fallback to sklearn GradientBoostingRegressor.")
    LGBM_AVAILABLE = False
    lgb = None

FEATURE_COLS = [
    "event_count", "conflict_event_count", "protest_event_count", "cooperation_event_count",
    "avg_goldstein", "avg_tone", "total_mentions", "total_fatalities",
    "event_count_mom_change", "event_count_3m_change", "days_since_last_conflict",
    "population", "gdp_per_capita", "risk_category_conflict_pct",
    "risk_index_lag_1", "risk_index_lag_3", "conflict_event_count_lag_1",
    "fatalities_lag_1", "protest_count_lag_1", "avg_goldstein_lag_1", "avg_tone_lag_1",
    "event_count_rolling_3", "event_count_rolling_6",
    "fatalities_rolling_3", "conflict_event_count_rolling_3"
]

TARGET = settings.model.get("target", "next_month_risk_index")

class ModelTrainer:
    def __init__(self):
        self.project_root = Path(__file__).resolve().parent.parent.parent
        self.db = DuckDBManager()
        raw_path = Path(settings.model.get("model_path", "models/risk_model.lgb"))
        if not raw_path.is_absolute():
            self.model_path = self.project_root / raw_path
        else:
            self.model_path = raw_path
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # SQLite tracking URI for MLflow locally
        try:
            db_file = (self.project_root / "mlruns.db").as_posix()
            mlflow.set_tracking_uri(f"sqlite:///{db_file}")
            mlflow.set_experiment("geosentinel_risk_forecast")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")

    def load_data(self):
        logger.info("Loading features for training...")
        df = self.db.get_features()

        df_trainable = df.dropna(subset=[TARGET]) if TARGET in df.columns else df

        train_end = str(settings.model.get("train_year_end", 2022)) + "-12"
        val_year = str(settings.model.get("val_year", 2023))
        test_start = str(settings.model.get("test_year_start", 2024)) + "-01"

        self.train_df = df_trainable[df_trainable['year_month'] <= train_end].copy()
        self.val_df = df_trainable[df_trainable['year_month'].str.startswith(val_year)].copy()
        self.test_df = df_trainable[df_trainable['year_month'] >= test_start].copy()

        logger.info(f"Data split: Train={len(self.train_df)}, Val={len(self.val_df)}, Test={len(self.test_df)}")

        for d in [self.train_df, self.val_df, self.test_df]:
            if d.empty:
                continue
            d['days_since_last_conflict'] = d['days_since_last_conflict'].fillna(0)
            d['avg_goldstein'] = d['avg_goldstein'].fillna(-999)
            d['avg_tone'] = d['avg_tone'].fillna(-999)
            d['population'] = d['population'].fillna(d['population'].median() if not d['population'].isna().all() else 0)
            d['gdp_per_capita'] = d['gdp_per_capita'].fillna(d['gdp_per_capita'].median() if not d['gdp_per_capita'].isna().all() else 0)
            d.fillna(0, inplace=True)

    def run_baselines(self):
        logger.info("Running baseline models on test set...")
        if self.test_df.empty or TARGET not in self.test_df.columns:
            self.mae_pers = 0.0
            return

        y_test = self.test_df[TARGET]

        preds_persistence = self.test_df['georisk_index'] if 'georisk_index' in self.test_df.columns else y_test
        mae_pers = mean_absolute_error(y_test, preds_persistence)
        rmse_pers = mean_squared_error(y_test, preds_persistence)
        r2_pers = r2_score(y_test, preds_persistence)

        ridge = Ridge(alpha=1.0)
        X_train = self.train_df[FEATURE_COLS]
        y_train = self.train_df[TARGET]
        X_test = self.test_df[FEATURE_COLS]

        ridge.fit(X_train, y_train)
        preds_ridge = ridge.predict(X_test)

        mae_ridge = mean_absolute_error(y_test, preds_ridge)
        rmse_ridge = mean_squared_error(y_test, preds_ridge)
        r2_ridge = r2_score(y_test, preds_ridge)

        logger.info(f"Persistence Baseline -> MAE: {mae_pers:.3f}, RMSE: {rmse_pers:.3f}, R2: {r2_pers:.3f}")
        logger.info(f"Ridge Baseline       -> MAE: {mae_ridge:.3f}, RMSE: {rmse_ridge:.3f}, R2: {r2_ridge:.3f}")

        reports_dir = self.project_root / "reports"
        reports_dir.mkdir(exist_ok=True)
        pd.DataFrame([
            {"Model": "Persistence", "MAE": mae_pers, "RMSE": rmse_pers, "R2": r2_pers},
            {"Model": "Ridge", "MAE": mae_ridge, "RMSE": rmse_ridge, "R2": r2_ridge},
        ]).to_csv(reports_dir / "model_comparison.csv", index=False)

        self.mae_pers = mae_pers

    def optimize_lgb(self):
        if not LGBM_AVAILABLE:
            return {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 5}

        X_train = self.train_df[FEATURE_COLS]
        y_train = self.train_df[TARGET]
        X_val = self.val_df[FEATURE_COLS]
        y_val = self.val_df[TARGET]

        def objective(trial):
            params = {
                "objective": "regression",
                "metric": "mae",
                "verbosity": -1,
                "num_leaves": trial.suggest_int("num_leaves", 20, 150),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 50, 200),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": 42
            }

            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="mae",
                callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
            )
            preds = model.predict(X_val)
            return mean_absolute_error(y_val, preds)

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=5)
        logger.info(f"Best Optuna MAE: {study.best_value}")
        return study.best_params

    def train_final_model(self, best_params):
        X_train = self.train_df[FEATURE_COLS]
        y_train = self.train_df[TARGET]
        X_val = self.val_df[FEATURE_COLS]
        y_val = self.val_df[TARGET]
        X_test = self.test_df[FEATURE_COLS]
        y_test = self.test_df[TARGET]

        if LGBM_AVAILABLE:
            model = lgb.LGBMRegressor(**best_params, random_state=42)
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                eval_metric="mae",
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
        else:
            logger.info("Training sklearn GradientBoostingRegressor fallback model...")
            model = GradientBoostingRegressor(
                n_estimators=best_params.get("n_estimators", 100),
                learning_rate=best_params.get("learning_rate", 0.1),
                max_depth=best_params.get("max_depth", 5),
                random_state=42
            )
            model.fit(X_train, y_train)

        train_preds = model.predict(X_train)
        val_preds = model.predict(X_val)
        test_preds = model.predict(X_test) if not X_test.empty else val_preds
        y_test_eval = y_test if not y_test.empty else y_val

        metrics = {
            "train_mae": float(mean_absolute_error(y_train, train_preds)),
            "val_mae": float(mean_absolute_error(y_val, val_preds)),
            "test_mae": float(mean_absolute_error(y_test_eval, test_preds)),
            "test_rmse": float(mean_squared_error(y_test_eval, test_preds)),
            "test_r2": float(r2_score(y_test_eval, test_preds))
        }

        logger.info(f"Model Test Metrics: {metrics}")
        joblib.dump(model, self.model_path)

        version_str = datetime.now().strftime("v_%Y%m%d_%H%M%S")
        meta = {
            "model_version": version_str,
            "train_date": datetime.now(),
            "train_rows": len(X_train),
            "val_mae": metrics['val_mae'],
            "test_mae": metrics['test_mae'],
            "test_rmse": metrics['test_rmse'],
            "test_r2": metrics['test_r2'],
            "feature_list": json.dumps(FEATURE_COLS),
            "hyperparameters": json.dumps(best_params)
        }
        self.db.insert_model_metadata(meta)

        comp_path = self.project_root / "reports/model_comparison.csv"
        if comp_path.exists():
            df_comp = pd.read_csv(comp_path)
            new_row = {"Model": "LightGBM" if LGBM_AVAILABLE else "GradientBoosting", "MAE": metrics['test_mae'], "RMSE": metrics['test_rmse'], "R2": metrics['test_r2']}
            df_comp = pd.concat([df_comp, pd.DataFrame([new_row])], ignore_index=True)
            df_comp['Improvement vs Persistence'] = getattr(self, 'mae_pers', 0.0) - df_comp['MAE']
            df_comp.to_csv(comp_path, index=False)
            
        logger.info("Model training complete.")

    def run(self):
        self.load_data()
        if len(self.train_df) == 0:
            logger.error("No training data available. Aborting.")
            return

        self.run_baselines()
        best_params = self.optimize_lgb()
        self.train_final_model(best_params)

if __name__ == "__main__":
    ModelTrainer().run()
