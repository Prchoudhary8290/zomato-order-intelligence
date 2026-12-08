# Cancellation Risk Classification and Neural Challenger

## 1. Five-Way Stratified CV Benchmark
- Cancel rate on train: `0.0529` (`pos_weight = 17.91`).

| Classifier | 5-Fold ROC-AUC | 5-Fold PR-AUC | 5-Fold F1 |
|---|---:|---:|---:|
| DummyPrior | 0.5000 +/- 0.0000 | 0.0529 +/- 0.0002 | 0.0000 |
| LogisticRegression | 0.7618 +/- 0.0248 | 0.2164 +/- 0.0322 | 0.0532 |
| LogisticBalanced | 0.7612 +/- 0.0250 | 0.2048 +/- 0.0253 | 0.1988 |
| RandomForestBalanced | 0.7221 +/- 0.0353 | 0.1513 +/- 0.0184 | 0.1973 |
| XGBoostWeighted | 0.7277 +/- 0.0319 | 0.1875 +/- 0.0300 | 0.2178 |

## 2. Cost Optimisation (FN = INR 120, FP = INR 15)
- Optimal OOF threshold: **`0.66`** (`models/cancel_threshold.json`). Pipeline: `models/cancel_pipeline.joblib`.

| Split / Rule | Thresh | TP | FP | FN | Prec | Rec | Cost (INR) | Cost/Order |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train OOF (Opt) | 0.66 | 162 | 616 | 344 | 0.2082 | 0.3202 | 50520 | 5.2801 |
| Test (0.50) | 0.50 | 70 | 405 | 57 | 0.1474 | 0.5512 | 12915 | 5.3992 |
| Test (Opt) | 0.66 | 50 | 172 | 77 | 0.2252 | 0.3937 | 11820 | 4.9415 |

- Test ROC-AUC: **0.7623**, Test PR-AUC: **0.1898**.

## 3. SHAP Additivity Check
- Expected margin: `0.097690`, max additivity error across 200 test orders: **`1.19e-06`**.

| Rank | Feature | Mean |SHAP| |
|---:|---|---:|
| 1 | `num__rider_load` | 0.4941 |
| 2 | `num__order_value_inr` | 0.4132 |
| 3 | `num__distance_km` | 0.3938 |
| 4 | `cat__payment_mode_cod` | 0.3632 |
| 5 | `cat__weather_heavy_rain` | 0.1349 |
| 6 | `num__cust_freq` | 0.1001 |
| 7 | `num__rest_freq` | 0.0802 |
| 8 | `num__rest_rating` | 0.0799 |

## 4. PyTorch 64->32 Neural Challenger
- BatchNorm + ReLU MLP trained with weighted BCE and PR-AUC early stopping (best epoch `8`, val PR-AUC `0.2045`).
- Checkpoint `models/cancel_neural.pt` reload max diff: **`0.00e+00`**.

| Epoch | Train Loss | Val PR-AUC | Val ROC-AUC |
|---:|---:|---:|---:|
| 1 | 1.2645 | 0.1274 | 0.7123 |
| 8 | 1.0107 | 0.2045 | 0.7546 |
| 15 | 0.9381 | 0.1987 | 0.7430 |

| Model | Test ROC-AUC | Test PR-AUC | Cost @ Opt Thresh (INR) |
|---|---:|---:|---:|
| XGBoost | 0.7623 | 0.1898 | 11820 |
| PyTorch 64-32 MLP | 0.7693 | 0.2305 | 11280 |
