# Part C — Stage 3: PyTorch Neural Challenger (ETA)

## 1. Architecture & Training Setup
To benchmark a neural alternative against our linear and tree-based ETA regressors, we trained `TabularETANet` (`seed=42`) using PyTorch on Apple Silicon (`mps`):
- **Features & Preprocessing:** Same feature engineering (`src/features.py`) with training-fit median imputation + `StandardScaler` for numeric features and `OneHotEncoder(handle_unknown="ignore")` for categorical features.
- **Network & Optimization:** Two hidden layers (`128 -> 64` with `ReLU` and `Dropout(0.15)`), trained for `25` epochs (`batch_size=128`, `AdamW` with `lr=1e-3`, `weight_decay=1e-4`, `MSELoss`), keeping the checkpoint with lowest validation RMSE (`models/eta_pytorch_mlp.pt`).

## 2. Training Progression & Test Performance
- **Epoch 01/25:** Train MSE = `2430.2567` | Val RMSE = `30.9800`
- **Epoch 10/25:** Train MSE = `31.1912` | Val RMSE = `5.2101`
- **Epoch 20/25:** Train MSE = `29.3475` | Val RMSE = `5.1294`
- **Epoch 25/25:** Train MSE = `28.9140` | Val RMSE = `5.1080`
- **Best Validation RMSE:** `5.1031` (`device=mps`)
- **Held-Out Test Metrics:** Test MAE = `3.5346`, Test RMSE = `4.8451`, Test R² = `0.8868`

## 3. Comparison with Stage 1 Models
While `TabularETANet` converges cleanly and reaches a strong test R² of **0.8868** (test RMSE **4.8451**), `ridge` from Stage 1 (`models/eta_best.joblib`) still edges it out slightly on test RMSE (**4.7456**) and remains faster and simpler to serve for tabular ETA prediction. Metrics are logged to `experiments/experiment_log.csv` under `stage="C3_neural"`.
