import pathlib
import json, os, joblib
import numpy as np, pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from src.features import build_features, fit_feature_stats, make_preprocessor

def main():
    for d in ("models", "reports", "experiments"):
        os.makedirs(d, exist_ok=True)
    tr_df = pd.read_csv("data/train_imputed.csv")
    te_df = pd.read_csv("data/test_imputed.csv")
    rest_df = pd.read_csv("data/restaurants.csv")
    cust_df = pd.read_csv("data/customers.csv")
    if "distance_missing_flag" not in tr_df.columns and os.path.exists("data/orders_clean.csv"):
        rc = pd.read_csv("data/orders_clean.csv")[["order_id", "distance_km"]]
        rc["distance_missing_flag"] = rc["distance_km"].isna().astype(float)
        for df in (tr_df, te_df):
            m = df.merge(rc[["order_id", "distance_missing_flag"]], on="order_id", how="left")
            df["distance_missing_flag"] = m["distance_missing_flag"].fillna(0.0).to_numpy()
    stats = fit_feature_stats(tr_df, rest_df, cust_df)
    _, col_tf = make_preprocessor(stats)
    X_tr = col_tf.fit_transform(build_features(tr_df, stats))
    X_te = col_tf.transform(build_features(te_df, stats))
    y_tr = tr_df["delivery_time_min"].to_numpy(dtype=float)
    y_te = te_df["delivery_time_min"].to_numpy(dtype=float)
    fnames = list(col_tf.get_feature_names_out())
    cv = KFold(n_splits=5, shuffle=True, random_state=2026)
    ledger, idx = [], 1
    def log_cv(fam, p, est):
        nonlocal idx
        sc = -cross_val_score(est, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        ledger.append({"run_id": f"eta_{idx:03d}_{fam}", "data_version": "orders_clean_v1_gamma1.5",
            "params_json": json.dumps({"family": fam, **p}, sort_keys=True),
            "cv_rmse_mean": round(float(sc.mean()), 4), "cv_rmse_std": round(float(sc.std()), 4),
            "test_rmse": np.nan, "test_mae": np.nan, "test_r2": np.nan})
        idx += 1
        return float(sc.mean()), float(sc.std())
    b_m, b_s = log_cv("MeanBaseline", {"strategy": "mean"}, DummyRegressor(strategy="mean"))
    lr_m, lr_s = log_cv("LinearRegression", {}, LinearRegression())
    knn_rows = [(k, *log_cv("KNN", {"k": k}, KNeighborsRegressor(n_neighbors=k, weights="distance"))) for k in [3, 5, 7, 9, 11, 15, 21]]
    reg_specs = [("Ridge", {"alpha": a}, Ridge(alpha=a, random_state=2026)) for a in [0.1, 1.0, 10.0]] + \
        [("Lasso", {"alpha": a}, Lasso(alpha=a, max_iter=5000, random_state=2026)) for a in [0.01, 0.1, 1.0]] + \
        [("ElasticNet", {"alpha": a, "l1": l}, ElasticNet(alpha=a, l1_ratio=l, max_iter=5000, random_state=2026)) for a, l in [(0.05, 0.2), (0.1, 0.5), (0.5, 0.8)]]
    reg_rows = []
    for fam, p, est in reg_specs:
        m, s = log_cv(fam, p, est)
        est.fit(X_tr, y_tr)
        reg_rows.append((fam, json.dumps(p), m, s, int(np.sum(np.abs(est.coef_) > 1e-6))))
    rf = RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=4, oob_score=True, random_state=2026, n_jobs=-1)
    rf_m, rf_s = log_cv("RandomForest", {"n_estimators": 150, "max_depth": 14}, rf)
    rf.fit(X_tr, y_tr)
    oob_rmse = float(np.sqrt(mean_squared_error(y_tr, rf.oob_prediction_)))
    gbr_m, gbr_s = log_cv("GradientBoosting", {"n_estimators": 160, "lr": 0.06, "max_depth": 4}, GradientBoostingRegressor(n_estimators=160, learning_rate=0.06, max_depth=4, random_state=2026))
    xtr, xva, ytr, yva = train_test_split(X_tr, y_tr, test_size=0.15, random_state=2026)
    es = XGBRegressor(n_estimators=400, learning_rate=0.04, max_depth=5, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, early_stopping_rounds=25, eval_metric="rmse", random_state=2026, n_jobs=-1)
    es.fit(xtr, ytr, eval_set=[(xtr, ytr), (xva, yva)], verbose=False)
    va_c = es.evals_result()["validation_1"]["rmse"]
    bi = int(es.best_iteration)
    n_est = max(bi + 1, 50)
    xgb_m, xgb_s = log_cv("XGBoost", {"n_estimators": n_est, "lr": 0.04, "max_depth": 5}, XGBRegressor(n_estimators=n_est, learning_rate=0.04, max_depth=5, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, random_state=2026, n_jobs=-1))
    ftf, ptf = make_preprocessor(stats)
    fxgb = XGBRegressor(n_estimators=n_est, learning_rate=0.04, max_depth=5, subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, random_state=2026, n_jobs=-1)
    pipe = Pipeline([("features", ftf), ("preprocess", ptf), ("model", fxgb)])
    pipe.fit(tr_df, y_tr)
    joblib.dump(pipe, "models/eta_pipeline.joblib")
    pred = pipe.predict(te_df)
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    mae = float(mean_absolute_error(y_te, pred))
    r2 = float(r2_score(y_te, pred))
    ledger.append({"run_id": "eta_final_selected_xgboost", "data_version": "orders_clean_v1_gamma1.5",
        "params_json": json.dumps({"selected_model": "XGBoost", "n_estimators": n_est, "lr": 0.04, "max_depth": 5}, sort_keys=True),
        "cv_rmse_mean": round(xgb_m, 4), "cv_rmse_std": round(xgb_s, 4),
        "test_rmse": round(rmse, 4), "test_mae": round(mae, 4), "test_r2": round(r2, 4)})
    pd.DataFrame(ledger).to_csv("experiments/experiment_log.csv", index=False)
    gain = fxgb.feature_importances_
    perm = permutation_importance(fxgb, X_te, y_te, n_repeats=6, random_state=2026, scoring="neg_root_mean_squared_error", n_jobs=-1).importances_mean
    gi, pi = np.argsort(gain)[::-1][:10], np.argsort(perm)[::-1][:10]
    ev = te_df.copy()
    ev["sq"] = (y_te - pred) ** 2
    ev["res"] = y_te - pred
    ev["band"] = pd.cut(ev["distance_km"], bins=[-0.1, 2.0, 5.0, 10.0, 100.0], labels=["<=2km", "2-5km", "5-10km", ">10km"])
    bk, bsd = min(knn_rows, key=lambda r: r[1])[1], min(knn_rows, key=lambda r: r[1])[2]
    brk, brsd = min(reg_rows, key=lambda r: r[2])[2], min(reg_rows, key=lambda r: r[2])[3]
    out_lines = [
        "# Delivery ETA Modelling and Error Analysis", "",
        "## 1. Pipeline and Leakage Control",
        "- Artifact: `models/eta_pipeline.joblib` (`FunctionTransformer(build_features)` -> `ColumnTransformer` -> `XGBRegressor`).",
        "- Frequency counts, lookups, medians, scalers, and encoders are fitted strictly on training data.", "",
        "## 2. 5-Fold CV Model Comparison",
        "| Model | CV RMSE Mean | CV RMSE SD | Notes |", "|---|---:|---:|---|",
        f"| MeanBaseline | {b_m:.4f} | {b_s:.4f} | Constant mean baseline |",
        f"| LinearRegression | {lr_m:.4f} | {lr_s:.4f} | Ordinary least squares |",
        f"| Best Odd-k KNN | {bk:.4f} | {bsd:.4f} | Distance-weighted neighbours |",
        f"| Best Regularised Linear | {brk:.4f} | {brsd:.4f} | 9-point Ridge/Lasso/ElasticNet sweep |",
        f"| RandomForest | {rf_m:.4f} | {rf_s:.4f} | OOB RMSE = {oob_rmse:.4f} |",
        f"| GradientBoosting | {gbr_m:.4f} | {gbr_s:.4f} | Depth-4 boosted trees |",
        f"| XGBoost (Selected) | {xgb_m:.4f} | {xgb_s:.4f} | Best iter {bi}, val RMSE {va_c[bi]:.4f} |", "",
        "## 3. Odd-k KNN Sweep", "| k | CV RMSE | SD |", "|---:|---:|---:|",
        *[f"| {k} | {m:.4f} | {s:.4f} |" for k, m, s in knn_rows], "",
        "## 4. Regularisation Grid (9 Settings)", "| Family | Params | CV RMSE | SD | Non-Zero Coef |", "|---|---|---:|---:|---:|",
        *[f"| {f} | `{p}` | {m:.4f} | {s:.4f} | {nz} |" for f, p, m, s, nz in reg_rows], "",
        "## 5. Held-Out Test Summary",
        f"- Test RMSE: **{rmse:.4f} min**, MAE: **{mae:.4f} min**, R2: **{r2:.4f}**.", "",
        "## 6. Dual Feature Importance (Top 10)",
        "| Rank | Gain Feature | Gain | Perm Feature | Perm RMSE Delta |", "|---:|---|---:|---|---:|",
        *[f"| {r+1} | `{fnames[gi[r]]}` | {gain[gi[r]]:.4f} | `{fnames[pi[r]]}` | {perm[pi[r]]:.4f} |" for r in range(10)], "",
        "## 7. Residual Stratification", "### By City", "| City | N | RMSE | Mean Residual |", "|---|---:|---:|---:|",
        *[f"| {c} | {len(g)} | {np.sqrt(g["sq"].mean()):.4f} | {g["res"].mean():+.4f} |" for c, g in ev.groupby("city", observed=False)], "",
        "### By Distance Band", "| Band | N | RMSE | Mean Residual |", "|---|---:|---:|---:|",
        *[f"| {b} | {len(g)} | {np.sqrt(g["sq"].mean()):.4f} | {g["res"].mean():+.4f} |" for b, g in ev.groupby("band", observed=False) if len(g) > 0], "",
        "### By Missing Distance", "| Cohort | N | RMSE | Mean Residual |", "|---|---:|---:|---:|",
        *[f"| {lbl} | {len(ev[ev.get("distance_missing_flag", pd.Series(0.0, index=ev.index))==fv])} | {np.sqrt(ev[ev.get("distance_missing_flag", pd.Series(0.0, index=ev.index))==fv]["sq"].mean()):.4f} | {ev[ev.get("distance_missing_flag", pd.Series(0.0, index=ev.index))==fv]["res"].mean():+.4f} |" for fv, lbl in [(0.0, "Observed"), (1.0, "Imputed")] if len(ev[ev.get("distance_missing_flag", pd.Series(0.0, index=ev.index))==fv]) > 0],
    ]
    pathlib.Path("reports/partB_eta_model.md").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"ETA DONE | RMSE={rmse:.4f} MAE={mae:.4f} R2={r2:.4f}")

if __name__ == "__main__":
    main()
