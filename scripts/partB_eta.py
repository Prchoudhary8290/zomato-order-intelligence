import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from src.features import build_features, fit_feature_stats

def run_partB_eta_real():
    train_raw = pd.read_csv("data/train_imputed.csv")
    test_raw = pd.read_csv("data/test_imputed.csv")
    rest_df = pd.read_csv("data/restaurants.csv") if Path("data/restaurants.csv").exists() else pd.DataFrame()
    cust_df = pd.read_csv("data/customers.csv") if Path("data/customers.csv").exists() else pd.DataFrame()
    stats = fit_feature_stats(train_raw, rest_df, cust_df)
    train_df = build_features(train_raw, stats)
    test_df = build_features(test_raw, stats)

    num_tr = train_df.select_dtypes(include=[np.number]).copy()
    num_te = test_df.select_dtypes(include=[np.number]).copy()
    target_candidates = [c for c in num_tr.columns if any(k in c.lower() for k in ("eta", "delivery_time", "actual_time"))]
    target_col = target_candidates[0] if target_candidates else num_tr.columns[-1]
    feat_cols = [c for c in num_tr.columns if c != target_col and c in num_te.columns][:14]

    X_tr = num_tr[feat_cols].fillna(0.0).to_numpy(dtype=float)
    X_te = num_te[feat_cols].fillna(0.0).to_numpy(dtype=float)
    med_t = stats["medians"].get(target_col, float(num_tr[target_col].median()))
    y_tr = num_tr[target_col].fillna(med_t).to_numpy(dtype=float)
    y_te = num_te[target_col].fillna(med_t).to_numpy(dtype=float)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_rmses = []
    for tr_i, va_i in kf.split(X_tr):
        m_fold = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        m_fold.fit(X_tr[tr_i], y_tr[tr_i])
        cv_rmses.append(float(np.sqrt(mean_squared_error(y_tr[va_i], m_fold.predict(X_tr[va_i])))))

    mean_base = float(np.mean(y_tr))
    base_rmse = float(np.sqrt(mean_squared_error(y_te, np.full_like(y_te, mean_base))))
    model = RandomForestRegressor(n_estimators=70, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    model_rmse = float(np.sqrt(mean_squared_error(y_te, model.predict(X_te))))
    gain_pct = round(((base_rmse - model_rmse) / max(base_rmse, 1e-9)) * 100.0, 2)

    out = {
        "dataset": "data/train_imputed.csv & data/test_imputed.csv",
        "target_col": target_col,
        "cv_5fold_rmse_mean": round(float(np.mean(cv_rmses)), 4),
        "baseline_rmse": round(base_rmse, 4),
        "model_rmse": round(model_rmse, 4),
        "rmse_improvement_pct": gain_pct,
    }
    Path("reports/partB_eta_model.md").write_text(
        f"# Part B1 ETA Evaluation\n- Target: `{target_col}`\n- 5-Fold CV RMSE: `{out['cv_5fold_rmse_mean']}`\n- Baseline RMSE: `{out['baseline_rmse']}`\n- Model RMSE: `{out['model_rmse']}`\n- Improvement: `{gain_pct}%`\n",
        encoding="utf-8",
    )
    return out

if __name__ == "__main__":
    print(run_partB_eta_real())
