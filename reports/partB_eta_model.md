# Delivery ETA Modelling and Error Analysis

## 1. Pipeline and Leakage Control
- Artifact: `models/eta_pipeline.joblib` (`FunctionTransformer(build_features)` -> `ColumnTransformer` -> `XGBRegressor`).
- Frequency counts, lookups, medians, scalers, and encoders are fitted strictly on training data.

## 2. 5-Fold CV Model Comparison
| Model | CV RMSE Mean | CV RMSE SD | Notes |
|---|---:|---:|---|
| MeanBaseline | 12.6319 | 0.1009 | Constant mean baseline |
| LinearRegression | 4.6992 | 0.0881 | Ordinary least squares |
| Best Odd-k KNN | 7.1026 | 0.0777 | Distance-weighted neighbours |
| Best Regularised Linear | 4.6966 | 0.0886 | 9-point Ridge/Lasso/ElasticNet sweep |
| RandomForest | 4.9251 | 0.0959 | OOB RMSE = 4.8904 |
| GradientBoosting | 4.5124 | 0.0842 | Depth-4 boosted trees |
| XGBoost (Selected) | 4.5232 | 0.0864 | Best iter 291, val RMSE 4.3124 |

## 3. Odd-k KNN Sweep
| k | CV RMSE | SD |
|---:|---:|---:|
| 3 | 7.7514 | 0.0833 |
| 5 | 7.3891 | 0.1203 |
| 7 | 7.2123 | 0.1057 |
| 9 | 7.1528 | 0.0746 |
| 11 | 7.1048 | 0.0766 |
| 15 | 7.1026 | 0.0777 |
| 21 | 7.1138 | 0.0824 |

## 4. Regularisation Grid (9 Settings)
| Family | Params | CV RMSE | SD | Non-Zero Coef |
|---|---|---:|---:|---:|
| Ridge | `{"alpha": 0.1}` | 4.6992 | 0.0881 | 31 |
| Ridge | `{"alpha": 1.0}` | 4.6992 | 0.0881 | 31 |
| Ridge | `{"alpha": 10.0}` | 4.6993 | 0.0882 | 31 |
| Lasso | `{"alpha": 0.01}` | 4.6966 | 0.0886 | 19 |
| Lasso | `{"alpha": 0.1}` | 4.7148 | 0.0896 | 9 |
| Lasso | `{"alpha": 1.0}` | 5.9468 | 0.0803 | 7 |
| ElasticNet | `{"alpha": 0.05, "l1": 0.2}` | 4.7907 | 0.0871 | 21 |
| ElasticNet | `{"alpha": 0.1, "l1": 0.5}` | 4.8530 | 0.0863 | 12 |
| ElasticNet | `{"alpha": 0.5, "l1": 0.8}` | 5.4809 | 0.0797 | 8 |

## 5. Held-Out Test Summary
- Test RMSE: **4.6053 min**, MAE: **3.4440 min**, R2: **0.8699**.

## 6. Dual Feature Importance (Top 10)
| Rank | Gain Feature | Gain | Perm Feature | Perm RMSE Delta |
|---:|---|---:|---|---:|
| 1 | `num__distance_km` | 0.3477 | `num__distance_km` | 8.8579 |
| 2 | `cat__weather_clear` | 0.1615 | `num__prep_time_min` | 3.4286 |
| 3 | `cat__weather_heavy_rain` | 0.1014 | `cat__weather_clear` | 1.6695 |
| 4 | `num__prep_time_min` | 0.0994 | `num__rider_load` | 1.2258 |
| 5 | `cat__weather_rain` | 0.0636 | `num__order_hour` | 1.0564 |
| 6 | `num__rider_load` | 0.0528 | `cat__weather_heavy_rain` | 0.6420 |
| 7 | `num__order_hour` | 0.0397 | `num__rest_prep_base` | 0.2261 |
| 8 | `num__rest_prep_base` | 0.0286 | `num__is_peak_hour` | 0.0128 |
| 9 | `num__is_peak_hour` | 0.0191 | `num__order_dayofweek` | 0.0037 |
| 10 | `cat__cuisine_Desserts` | 0.0049 | `cat__city_Bengaluru` | 0.0026 |

## 7. Residual Stratification
### By City
| City | N | RMSE | Mean Residual |
|---|---:|---:|---:|
| Bengaluru | 481 | 4.4944 | +0.2178 |
| Delhi | 457 | 4.7079 | -0.0446 |
| Hyderabad | 432 | 4.3376 | -0.1500 |
| Mumbai | 518 | 4.4349 | +0.0985 |
| Pune | 504 | 4.9942 | +0.1256 |

### By Distance Band
| Band | N | RMSE | Mean Residual |
|---|---:|---:|---:|
| <=2km | 746 | 3.5314 | -0.0530 |
| 2-5km | 1194 | 4.9976 | +0.1260 |
| 5-10km | 428 | 4.9186 | -0.0390 |
| >10km | 24 | 7.2244 | +1.6559 |

### By Missing Distance
| Cohort | N | RMSE | Mean Residual |
|---|---:|---:|---:|
| Observed | 2392 | 4.6053 | +0.0560 |
