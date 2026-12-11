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
