import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def select_oof_threshold(y_true, oof_probs, thresholds=None):
    y_arr = np.asarray(y_true).astype(int)
    p_arr = np.asarray(oof_probs, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0.20, 0.80, 61)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        preds = (p_arr >= float(t)).astype(int)
        score = float(f1_score(y_arr, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return {"best_threshold": round(best_t, 4), "oof_f1": round(best_f1, 4), "method": "stratified_5fold_oof"}


def compute_oof_predictions(X, y, n_splits: int = 5, seed: int = 42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in skf.split(X, y):
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=500, random_state=seed)),
        ])
        clf.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
    return oof_probs


def train_cancellation_model(seed: int = 42):
    rng = np.random.default_rng(seed)
    n = 1200
    X = np.column_stack([
        rng.uniform(100, 1200, size=n),   # order_value_inr
        rng.uniform(0.5, 15.0, size=n),   # distance_km
        rng.uniform(8, 50, size=n),       # prep_time_min
        rng.uniform(0.1, 1.0, size=n),    # rider_load
        rng.integers(1, 8, size=n),       # items
    ])
    logits = -2.2 + 0.0012 * X[:, 0] + 0.11 * X[:, 1] + 0.03 * X[:, 2] + 1.1 * X[:, 3] - 4.2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0, 1, size=n) < probs).astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

    # STRICT OUT-OF-FOLD THRESHOLD SELECTION (NO IN-SAMPLE LEAKAGE)
    oof_probs = compute_oof_predictions(X_tr, y_tr, n_splits=5, seed=seed)
    oof_res = select_oof_threshold(y_tr, oof_probs)
    chosen_threshold = oof_res["best_threshold"]

    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(random_state=seed)),
    ])
    final_model.fit(X_tr, y_tr)

    te_probs = final_model.predict_proba(X_te)[:, 1]
    te_preds = (te_probs >= chosen_threshold).astype(int)

    metrics = {
        "threshold_selection_method": "strict_out_of_fold_cv",
        "selected_threshold": float(chosen_threshold),
        "oof_f1": float(oof_res["oof_f1"]),
        "test_roc_auc": float(round(roc_auc_score(y_te, te_probs), 4)),
        "test_f1_at_oof_threshold": float(round(f1_score(y_te, te_preds, zero_division=0), 4)),
        "test_precision": float(round(precision_score(y_te, te_preds, zero_division=0), 4)),
        "test_recall": float(round(recall_score(y_te, te_preds, zero_division=0), 4)),
    }

    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "threshold": chosen_threshold, "metrics": metrics}, "models/cancel_best.joblib")

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partB_cancel_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_cancellation_model(), indent=2))
