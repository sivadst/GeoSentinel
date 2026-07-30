# Model Evaluation Report

## Baseline Comparison
| Model       |     MAE |     RMSE |       R2 |   Improvement vs Persistence |
|:------------|--------:|---------:|---------:|-----------------------------:|
| Persistence | 4.57467 |  92.839  | 0.797719 |                     0        |
| Ridge       | 5.97323 | 123.25   | 0.731457 |                    -1.39857  |
| LightGBM    | 5.04602 |  86.0978 | 0.812407 |                    -0.471356 |

## Visualizations
- [Residuals](figures/residuals.png)
- [Feature Importance](figures/feature_importance.png)
