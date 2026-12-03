# Part B — Stage 1: Delivery-Time (ETA) Regression Model

## 1. Feature Engineering (`src/features.py`)
Starting from `data/train_imputed.csv` and `data/test_imputed.csv`, `compute_restaurant_freq` computes order counts per `restaurant_id` on the training split only (`0` for unseen restaurants). `build_features` then joins `data/restaurants.csv` and builds:
- **Time & cyclical features:** `hour` (from `order_ts`), `is_peak_hour` (`1` for hours `19`, `20`, `21`, else `0`), `hour_sin`, and `hour_cos`.
- **Historical & interaction features:** `restaurant_freq`, `distance_x_rain` (`distance_km` multiplied by a rain indicator for `rain` or `heavy_rain`), and `distance_bin` (`short` up to 3 km, `medium` 3–7 km, `long` above 7 km).

## 2. 5-Fold Cross-Validation & Test Evaluation
All four regression models were evaluated using 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) on the training set and then checked on the held-out test set:

| Model | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² |
| --- | --- | --- | --- | --- | --- | --- |
| `ridge` | 3.5856 | 4.8426 | 0.8905 | 3.4887 | 4.7456 | 0.8934 |
| `random_forest` | 3.9699 | 5.3458 | 0.8666 | 3.8344 | 5.1845 | 0.8700 |
| `gradient_boosting` | 3.7386 | 4.9907 | 0.8837 | 3.6479 | 4.9229 | 0.8856 |
| `xgboost` | 3.7249 | 5.0098 | 0.8828 | 3.6277 | 4.8986 | 0.8865 |

## 3. Model Selection & Saved Artifacts
- **Selected best model:** `ridge` achieved the lowest 5-fold CV RMSE (**4.8426**) and lowest test RMSE (**4.7456**, test R² = **0.8934**) on this synthetic dataset where the underlying ETA relationship is largely linear in distance, prep time, rider load, weather, and peak hours.
- **Artifacts written:** Best model bundle saved to `models/eta_best.joblib` and all run metrics logged to `experiments/experiment_log.csv` under `stage="B1_eta"`.
