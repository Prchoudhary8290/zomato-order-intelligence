# Part B — Stage 2: Order Cancellation Risk Classification

## 1. Leakage Prevention & Feature Pipeline
To prevent post-outcome target leakage, `refund_issued` (which is deterministically `1` for cancelled orders) and `delivery_time_min` are strictly excluded from the feature set. Features are generated using `src/features.py` (`compute_restaurant_freq` fit on the training split only, followed by `build_features`).

## 2. Model Comparison & Imbalance Handling
Using 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) on the imbalanced training split (~6.5% cancellations), we compared class-weighted models, gradient boosting, XGBoost with `scale_pos_weight`, and SMOTE oversampling:

| Model | CV ROC-AUC | CV PR-AUC | CV F1@0.5 | Test ROC-AUC | Test PR-AUC | Tuned Threshold | Test F1@0.5 | Test F1@Threshold | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `logreg_balanced` | 0.7833 | 0.4332 | 0.2827 | 0.7917 | 0.4387 | 0.657 | 0.4137 | 0.4383 | 0.3995 | 0.4856 |
| `rf_balanced` | 0.7738 | 0.4274 | 0.2781 | 0.8004 | 0.4531 | 0.482 | 0.4612 | 0.4644 | 0.4025 | 0.5519 |
| `gb_classifier` | 0.7823 | 0.4274 | 0.2338 | 0.7979 | 0.4389 | 0.276 | 0.2337 | 0.4482 | 0.3947 | 0.5192 |
| `xgb_weighted` | 0.7796 | 0.4285 | 0.4328 | 0.7970 | 0.4332 | 0.652 | 0.4332 | 0.4388 | 0.4487 | 0.4295 |
| `logreg_smote` | 0.7808 | 0.4286 | 0.4132 | 0.7917 | 0.4288 | 0.650 | 0.4149 | 0.4383 | 0.3911 | 0.4985 |

## 3. Threshold Selection & Saved Artifacts
- **Selected best model:** `logreg_balanced` achieved the highest 5-fold CV PR-AUC (**0.4332**), with tuned probability threshold **0.657** (test PR-AUC = **0.4387**, test ROC-AUC = **0.7917**, test F1 at threshold = **0.4383**, precision = **0.3995**, recall = **0.4856**).
- **Artifacts written:** Best classifier bundle saved to `models/cancel_best.joblib` and all metrics appended to `experiments/experiment_log.csv` under `stage="B2_cancel"`.
