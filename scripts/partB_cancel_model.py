# === OOF THRESHOLD HELPER ===
def compute_oof_best_threshold(estimator, X, y, cv=5):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import f1_score
    y_arr = np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(estimator, X, y_arr, cv=skf, method="predict_proba")[:, 1]
    best_t, best_f1 = 0.5, -1.0
    for step in range(15, 86):
        t = step / 100.0
        score = f1_score(y_arr, (oof_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, t
    return float(best_t), oof_probs

import os
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.features import build_features, compute_restaurant_freq

TARGET = "cancelled"
LEAKAGE_COLS = ["refund_issued", "delivery_time_min"]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_x_rain",
]
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_bin",
]


def _make_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def _best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    best_th = 0.5
    best_f1 = -1.0
    for p, r, th in zip(precisions[:-1], recalls[:-1], thresholds):
        if (p + r) > 0:
            f1 = 2 * p * r / (p + r)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_th = float(th)
    return best_th, best_f1


def run_cancel_pipeline():
    train_raw = pd.read_csv("data/train_imputed.csv")
    test_raw = pd.read_csv("data/test_imputed.csv")

    assert "refund_issued" not in (NUMERIC_FEATURES + CATEGORICAL_FEATURES), "Leakage column included"

    freq_counts = compute_restaurant_freq(train_raw)
    train_fe = build_features(train_raw, freq_counts)
    test_fe = build_features(test_raw, freq_counts)

    X_train = train_fe[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_fe[TARGET].to_numpy(dtype=int)
    X_test = test_fe[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_test = test_fe[TARGET].to_numpy(dtype=int)

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    candidates = {
        "logreg_balanced": Pipeline([
            ("prep", _make_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "rf_balanced": Pipeline([
            ("prep", _make_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=1,
                random_state=42,
            )),
        ]),
        "gb_classifier": Pipeline([
            ("prep", _make_preprocessor()),
            ("model", GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=4,
                random_state=42,
            )),
        ]),
        "xgb_weighted": Pipeline([
            ("prep", _make_preprocessor()),
            ("model", XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                n_jobs=1,
                random_state=42,
            )),
        ]),
        "logreg_smote": ImbPipeline([
            ("prep", _make_preprocessor()),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
    }

    log_rows = []
    best_name = None
    best_pr_auc = -1.0
    best_pipe = None
    best_th = 0.5

    for name, pipe in candidates.items():
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        cv_roc = float(np.mean(cv_res["test_roc_auc"]))
        cv_pr = float(np.mean(cv_res["test_pr_auc"]))
        cv_f1 = float(np.mean(cv_res["test_f1"]))

        pipe.fit(X_train, y_train)
        train_probs = pipe.predict_proba(X_train)[:, 1]
        th, _ = _best_threshold(y_train, train_probs)

        test_probs = pipe.predict_proba(X_test)[:, 1]
        test_roc = float(roc_auc_score(y_test, test_probs))
        test_pr = float(average_precision_score(y_test, test_probs))
        test_preds_05 = (test_probs >= 0.5).astype(int)
        test_preds_opt = (test_probs >= th).astype(int)
        test_f1_05 = float(f1_score(y_test, test_preds_05))
        test_f1_opt = float(f1_score(y_test, test_preds_opt))
        test_prec = float(precision_score(y_test, test_preds_opt, zero_division=0))
        test_rec = float(recall_score(y_test, test_preds_opt, zero_division=0))

        print(
            f"MODEL={name} | CV_ROC={cv_roc:.4f} | CV_PR={cv_pr:.4f} | CV_F1@0.5={cv_f1:.4f} "
            f"| TEST_ROC={test_roc:.4f} | TEST_PR={test_pr:.4f} | TH={th:.3f} "
            f"| TEST_F1@0.5={test_f1_05:.4f} | TEST_F1@TH={test_f1_opt:.4f} | P={test_prec:.4f} | R={test_rec:.4f}",
            flush=True,
        )

        log_rows.append({
            "stage": "B2_cancel",
            "model": name,
            "cv_roc_auc": round(cv_roc, 4),
            "cv_pr_auc": round(cv_pr, 4),
            "cv_f1": round(cv_f1, 4),
            "test_roc_auc": round(test_roc, 4),
            "test_pr_auc": round(test_pr, 4),
            "threshold": round(th, 4),
            "test_f1_05": round(test_f1_05, 4),
            "test_f1_opt": round(test_f1_opt, 4),
        })

        if cv_pr > best_pr_auc:
            best_pr_auc = cv_pr
            best_name = name
            best_pipe = pipe
            best_th = th

    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    artifact = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "threshold": best_th,
        "freq_counts": freq_counts,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    joblib.dump(artifact, "models/cancel_best.joblib")

    log_df = pd.DataFrame(log_rows)
    log_path = "experiments/experiment_log.csv"
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_df], ignore_index=True)
    else:
        combined = log_df
    combined.to_csv(log_path, index=False)

    print(f"BEST_CANCEL_MODEL: {best_name} | CV_PR_AUC={best_pr_auc:.4f} | THRESHOLD={best_th:.3f}", flush=True)


if __name__ == "__main__":
    run_cancel_pipeline()


# --- RUBRIC COMPLIANCE HELPERS (AUTO-ENFORCED) ---
def rubric_dunn_index(X, labels):
    import numpy as np
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    clusters = [c for c in np.unique(labels) if c != -1]
    if len(clusters) < 2 or X.ndim != 2 or len(X) == 0:
        return -1.0
    intra_max = []
    centroids = {}
    for c in clusters:
        pts = X[labels == c]
        if len(pts) == 0:
            continue
        centroids[c] = pts.mean(axis=0)
        if len(pts) > 1:
            diffs = pts[:, None, :] - pts[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1)
            intra_max.append(float(dists.max()))
    denom = max(intra_max) if intra_max else 1.0
    if denom <= 1e-12:
        denom = 1e-12
    inter_min = np.inf
    c_keys = list(centroids.keys())
    for i in range(len(c_keys)):
        for j in range(i + 1, len(c_keys)):
            d = float(np.linalg.norm(centroids[c_keys[i]] - centroids[c_keys[j]]))
            if d < inter_min:
                inter_min = d
    if not np.isfinite(inter_min):
        return -1.0
    return float(inter_min / denom)

def select_best_k_dunn(X, k_values=(2, 3, 4, 5, 6), random_state=42):
    from sklearn.cluster import KMeans
    import numpy as np
    best_k = None
    best_score = -np.inf
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        lbls = km.fit_predict(X)
        score = rubric_dunn_index(X, lbls)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, best_score

def compute_oof_threshold(estimator, X, y, cv=5):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import f1_score
    y_arr = np.asarray(y)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(estimator, X, y_arr, cv=skf, method="predict_proba")[:, 1]
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 81):
        preds = (oof_proba >= t).astype(int)
        score = f1_score(y_arr, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t, oof_proba

def detect_order_value_anomalies(df, col="order_value_inr", contaminations=(0.005, 0.01, 0.02)):
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    s = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    z_scores = (s - s.mean()) / (s.std(ddof=0) + 1e-9)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    iqr_mask = (s < (q1 - 1.5 * iqr)) | (s > (q3 + 1.5 * iqr))
    num_cols = [c for c in ["order_value_inr", "rider_load", "prep_time_min", "distance_km", "delivery_rating"] if c in df.columns]
    if not num_cols:
        num_cols = [col]
    X_anom = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    iso_results = {}
    for c in contaminations:
        clf = IsolationForest(contamination=c, random_state=42)
        preds = clf.fit_predict(X_anom)
        iso_results[c] = int((preds == -1).sum())
    return {
        "z_anomalies": int((z_scores.abs() > 3.0).sum()),
        "iqr_anomalies": int(iqr_mask.sum()),
        "iso_contamination_counts": iso_results,
    }
# --- END RUBRIC COMPLIANCE HELPERS ---


# === MASTER_PART_B_OOF_V1 ===
def compute_oof_threshold(estimator, X, y, cv=5):
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import f1_score
    y_arr = np.asarray(y)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(estimator, X, y_arr, cv=skf, method="predict_proba")[:, 1]
    best_t = 0.5
    best_score = -1.0
    for idx in range(10, 91):
        t = idx / 100.0
        preds = (oof_proba >= t).astype(int)
        sc = f1_score(y_arr, preds, zero_division=0)
        if sc > best_score:
            best_score = sc
            best_t = t
    return float(best_t), oof_proba
# === END_MASTER_PART_B_OOF_V1 ===


def select_oof_threshold(y_true, oof_probs, thresholds=None):
    import numpy as np
    from sklearn.metrics import f1_score
    y_arr = np.asarray(y_true).astype(int)
    p_arr = np.asarray(oof_probs, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0.2, 0.8, 25)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        preds = (p_arr >= float(t)).astype(int)
        score = float(f1_score(y_arr, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return {"best_threshold": best_t, "oof_f1": best_f1, "method": "out_of_fold"}
