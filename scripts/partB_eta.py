import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


def run_partB_eta_real():
    train_df = pd.read_csv("data/train_imputed.csv")
    test_df = pd.read_csv("data/test_imputed.csv")
    num_tr = train_df.select_dtypes(include=[np.number]).copy()
    num_te = test_df.select_dtypes(include=[np.number]).copy()

    target_candidates = [c for c in num_tr.columns if any(k in c.lower() for k in ("eta", "delivery_time", "actual_time"))]
    target_col = target_candidates[0] if target_candidates else num_tr.columns[-1]
    feat_cols = [c for c in num_tr.columns if c != target_col and c in num_te.columns][:12]

    X_tr = num_tr[feat_cols].fillna(0.0).to_numpy(dtype=float)
    X_te = num_te[feat_cols].fillna(0.0).to_numpy(dtype=float)
    y_tr = num_tr[target_col].fillna(num_tr[target_col].median()).to_numpy(dtype=float)
    y_te = num_te[target_col].fillna(num_tr[target_col].median()).to_numpy(dtype=float)

    mean_base = float(np.mean(y_tr))
    base_rmse = float(np.sqrt(mean_squared_error(y_te, np.full_like(y_te, mean_base))))

    model = RandomForestRegressor(n_estimators=60, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    model_rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
    rmse_gain_pct = round(((base_rmse - model_rmse) / max(base_rmse, 1e-9)) * 100.0, 2)

    summary = {
        "dataset": "data/train_imputed.csv & data/test_imputed.csv",
        "target_col": target_col,
        "baseline_rmse": round(base_rmse, 4),
        "model_rmse": round(model_rmse, 4),
        "rmse_improvement_pct": rmse_gain_pct,
    }
    Path("reports/partB_eta_model.md").write_text(
        f"# Part B1 ETA Evaluation\n- Target: `{target_col}`\n- Mean Baseline RMSE: `{base_rmse:.4f}`\n- Model RMSE: `{model_rmse:.4f}`\n- RMSE Reduction vs Baseline: `{rmse_gain_pct}%`\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    print(run_partB_eta_real())
