import json
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import optuna
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.duckdb_manager import DuckDBManager
from src.utils.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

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
        db_file = (self.project_root / "mlruns.db").as_posix()
        mlflow.set_tracking_uri(f"sqlite:///{db_file}")
        mlflow.set_experiment("geosentinel_risk_forecast")

    def load_data(self):
        logger.info("Loading features for training...")
        df = self.db.get_features()

        # We need target to train. We drop rows where TARGET is missing (the latest month)
        df_trainable = df.dropna(subset=[TARGET])

        # Temporal Split based on config or reasonable bounds
        # Let's say:
        # Train: <= 2022-12 (Wait, our data starts at 2000, so this is plenty)
        # Val: 2023
        # Test: >= 2024

        train_end = str(settings.model.get("train_year_end", 2022)) + "-12"
        val_year = str(settings.model.get("val_year", 2023))
        test_start = str(settings.model.get("test_year_start", 2024)) + "-01"

        self.train_df = df_trainable[df_trainable['year_month'] <= train_end].copy()
        self.val_df = df_trainable[df_trainable['year_month'].str.startswith(val_year)].copy()
        self.test_df = df_trainable[df_trainable['year_month'] >= test_start].copy()

        logger.info(f"Data split: Train={len(self.train_df)}, Val={len(self.val_df)}, Test={len(self.test_df)}")

        # Handle NA in features
        for d in [self.train_df, self.val_df, self.test_df]:
            d['days_since_last_conflict'] = d['days_since_last_conflict'].fillna(0)
            d['avg_goldstein'] = d['avg_goldstein'].fillna(-999)
            d['avg_tone'] = d['avg_tone'].fillna(-999)
            # Medians for population/gdp could be learned from train, but let's just do a simple fill for now
            d['population'] = d['population'].fillna(d['population'].median() if not d['population'].isna().all() else 0)
            d['gdp_per_capita'] = d['gdp_per_capita'].fillna(d['gdp_per_capita'].median() if not d['gdp_per_capita'].isna().all() else 0)

            # Fill lags that might be nan at start of series
            d.fillna(0, inplace=True)

    def run_baselines(self):
        logger.info("Running baseline models on test set...")

        y_test = self.test_df[TARGET]

        # 1. Persistence Model: next = current (which is risk_index_lag_1 conceptually, but we have georisk_index for current month t)
        preds_persistence = self.test_df['georisk_index']
        mae_pers = mean_absolute_error(y_test, preds_persistence)
        rmse_pers = mean_squared_error(y_test, preds_persistence, )
        r2_pers = r2_score(y_test, preds_persistence)

        # 2. Rolling Average 3M Model (of past risk)
        # Since 'georisk_index' is month t, 'risk_index_lag_1' is t-1, 'risk_index_lag_2' (not explicitly calculated but we have t-1, t-3).
        # For simplicity, we approximate rolling average with whatever past metrics we have, or simply use rolling event features.
        # Actually, let's just use rolling avg of georisk if we had it, but we can just use persistence as our primary baseline.

        # 3. Ridge Regression
        ridge = Ridge(alpha=1.0)
        X_train = self.train_df[FEATURE_COLS]
        y_train = self.train_df[TARGET]
        X_test = self.test_df[FEATURE_COLS]

        ridge.fit(X_train, y_train)
        preds_ridge = ridge.predict(X_test)

        mae_ridge = mean_absolute_error(y_test, preds_ridge)
        rmse_ridge = mean_squared_error(y_test, preds_ridge, )
        r2_ridge = r2_score(y_test, preds_ridge)

        logger.info(f"Persistence Baseline -> MAE: {mae_pers:.3f}, RMSE: {rmse_pers:.3f}, R2: {r2_pers:.3f}")
        logger.info(f"Ridge Baseline       -> MAE: {mae_ridge:.3f}, RMSE: {rmse_ridge:.3f}, R2: {r2_ridge:.3f}")

        # Save baseline results
        reports_dir = self.project_root / "reports"
        reports_dir.mkdir(exist_ok=True)
        pd.DataFrame([
            {"Model": "Persistence", "MAE": mae_pers, "RMSE": rmse_pers, "R2": r2_pers},
            {"Model": "Ridge", "MAE": mae_ridge, "RMSE": rmse_ridge, "R2": r2_ridge},
        ]).to_csv(reports_dir / "model_comparison.csv", index=False)

        self.mae_pers = mae_pers

    def optimize_lgb(self):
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
                "n_estimators": trial.suggest_int("n_estimators", 50, 500), # Reduced for sandbox speed
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": 42
            }

            model = lgb.LGBMRegressor(**params)

            # Use early stopping via fit params
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="mae",
                callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
            )

            preds = model.predict(X_val)
            mae = mean_absolute_error(y_val, preds)
            return mae

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=10) # 10 trials for sandbox limits

        logger.info(f"Best Optuna MAE: {study.best_value}")
        return study.best_params

    def train_final_model(self, best_params):
        X_train = self.train_df[FEATURE_COLS]
        y_train = self.train_df[TARGET]
        X_val = self.val_df[FEATURE_COLS]
        y_val = self.val_df[TARGET]
        X_test = self.test_df[FEATURE_COLS]
        y_test = self.test_df[TARGET]

        with mlflow.start_run(run_name="lgb_forecast"):
            mlflow.log_params(best_params)

            model = lgb.LGBMRegressor(**best_params, random_state=42)
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                eval_metric="mae",
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )

            # Predictions
            train_preds = model.predict(X_train)
            val_preds = model.predict(X_val)
            test_preds = model.predict(X_test)

            metrics = {
                "train_mae": mean_absolute_error(y_train, train_preds),
                "val_mae": mean_absolute_error(y_val, val_preds),
                "test_mae": mean_absolute_error(y_test, test_preds),
                "test_rmse": mean_squared_error(y_test, test_preds, ),
                "test_r2": r2_score(y_test, test_preds)
            }

            mlflow.log_metrics(metrics)
            logger.info(f"LightGBM Test Metrics: {metrics}")

            # Save Model
            joblib.dump(model, self.model_path)

            # Register in DuckDB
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

            # Update reports
            comp_path = self.project_root / "reports/model_comparison.csv"
            df_comp = pd.read_csv(comp_path)
            new_row = {"Model": "LightGBM", "MAE": metrics['test_mae'], "RMSE": metrics['test_rmse'], "R2": metrics['test_r2']}
            df_comp = pd.concat([df_comp, pd.DataFrame([new_row])], ignore_index=True)
            df_comp['Improvement vs Persistence'] = self.mae_pers - df_comp['MAE']
            df_comp.to_csv(comp_path, index=False)
            logger.info("Model training and logging complete.")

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
