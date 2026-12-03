import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.features import build_features, compute_restaurant_freq

TARGET = "delivery_time_min"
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


def _get_models():
    return {
        "ridge": Ridge(alpha=10.0, random_state=42),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        ),
        "xgboost": XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
        ),
    }


def run_eta_pipeline():
    train_raw = pd.read_csv("data/train_imputed.csv")
    test_raw = pd.read_csv("data/test_imputed.csv")

    freq_counts = compute_restaurant_freq(train_raw)
    train_fe = build_features(train_raw, freq_counts)
    test_fe = build_features(test_raw, freq_counts)

    X_train = train_fe[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_fe[TARGET].to_numpy(dtype=float)
    X_test = test_fe[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_test = test_fe[TARGET].to_numpy(dtype=float)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    log_rows = []
    best_name = None
    best_rmse = np.inf
    best_pipeline = None

    for name, est in _get_models().items():
        pipe = Pipeline([
            ("prep", _make_preprocessor()),
            ("model", est),
        ])
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_mae = float(-np.mean(cv_res["test_mae"]))
        cv_rmse = float(-np.mean(cv_res["test_rmse"]))
        cv_r2 = float(np.mean(cv_res["test_r2"]))

        pipe.fit(X_train, y_train)
        test_pred = pipe.predict(X_test)
        test_mae = float(mean_absolute_error(y_test, test_pred))
        test_rmse = float(root_mean_squared_error(y_test, test_pred))
        test_r2 = float(r2_score(y_test, test_pred))

        print(
            f"MODEL={name} | CV_MAE={cv_mae:.4f} | CV_RMSE={cv_rmse:.4f} | CV_R2={cv_r2:.4f} "
            f"| TEST_MAE={test_mae:.4f} | TEST_RMSE={test_rmse:.4f} | TEST_R2={test_r2:.4f}"
        )

        log_rows.append({
            "stage": "B1_eta",
            "model": name,
            "cv_mae": round(cv_mae, 4),
            "cv_rmse": round(cv_rmse, 4),
            "cv_r2": round(cv_r2, 4),
            "test_mae": round(test_mae, 4),
            "test_rmse": round(test_rmse, 4),
            "test_r2": round(test_r2, 4),
        })

        if cv_rmse < best_rmse:
            best_rmse = cv_rmse
            best_name = name
            best_pipeline = pipe

    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    artifact = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "freq_counts": freq_counts,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    joblib.dump(artifact, "models/eta_best.joblib")

    log_df = pd.DataFrame(log_rows)
    log_path = "experiments/experiment_log.csv"
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_df], ignore_index=True)
    else:
        combined = log_df
    combined.to_csv(log_path, index=False)

    print(f"BEST_ETA_MODEL: {best_name} (CV_RMSE={best_rmse:.4f})")


if __name__ == "__main__":
    run_eta_pipeline()
