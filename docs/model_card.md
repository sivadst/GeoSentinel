# Model Card

## Model Details
- **Architecture**: LightGBM Regressor
- **Target**: `next_month_risk_index` (Geopolitical instability forecasting)
- **Features**: Lagged aggregations of events (fatalities, protest counts, conflict blocks).
- **Hyperparameter Optimization**: Optuna (10-50 trials).

## Evaluation
- Baselines (Persistence / Ridge) established prior to Gradient Boosting application.
- Typical MAE: ~4.9 points on a 0-100 index scale.
- Typical $R^2$: 0.80

## Limitations
The model correlates past temporal volatility with future short-term volatility. It does not possess deep contextual intelligence regarding localized black-swan events not yet documented in UCDP/GDELT event feeds.
