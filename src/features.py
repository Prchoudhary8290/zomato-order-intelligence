import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ETA_NUMERIC_COLS = [
    "distance_km", "prep_time_min", "rider_load", "items", "order_value_inr",
    "order_hour", "order_dayofweek", "is_weekend", "is_peak_hour",
    "rest_rating", "rest_prep_base", "cust_orders_30d", "cust_cancel_rate_hist",
    "rest_freq", "cust_freq", "distance_missing_flag",
]
ETA_CATEGORICAL_COLS = ["city", "weather", "payment_mode", "cuisine", "is_gold"]


def _norm_cust_key(val):
    s = str(val).strip()
    if s.upper().startswith("CUST_"):
        s = s.split("_", 1)[1]
    try:
        return str(int(float(s)))
    except Exception:
        return s

def fit_feature_stats(train_df: pd.DataFrame, rest_df: pd.DataFrame, cust_df: pd.DataFrame) -> dict:
    rest_lookup = (
        rest_df[["restaurant_id", "cuisine", "rating", "avg_prep_min"]]
        .drop_duplicates("restaurant_id").set_index("restaurant_id").to_dict(orient="index")
    )
    cust_cols = [c for c in ["customer_id", "orders_30d", "cancel_rate_hist", "is_gold"] if c in cust_df.columns]
    cust_lookup = (
        cust_df[cust_cols].drop_duplicates("customer_id").set_index("customer_id").to_dict(orient="index")
    )
    return {
        "rest_lookup": rest_lookup,
        "cust_lookup": cust_lookup,
        "rest_counts": train_df["restaurant_id"].value_counts().to_dict(),
        "cust_counts": train_df["customer_id"].value_counts().to_dict(),
        "medians": {
            "rest_rating": float(rest_df["rating"].median()) if "rating" in rest_df.columns else 4.0,
            "rest_prep_base": float(rest_df["avg_prep_min"].median()) if "avg_prep_min" in rest_df.columns else 15.0,
            "cust_orders_30d": float(cust_df["orders_30d"].median()) if "orders_30d" in cust_df.columns else 3.0,
            "cust_cancel_rate_hist": float(cust_df["cancel_rate_hist"].median()) if "cancel_rate_hist" in cust_df.columns else 0.05,
            "distance_km": float(train_df["distance_km"].median()) if "distance_km" in train_df.columns else 3.5,
        },
    }

def build_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["order_ts"], errors="coerce")
    out["order_hour"] = ts.dt.hour.fillna(12).astype(float)
    out["order_dayofweek"] = ts.dt.dayofweek.fillna(0).astype(float)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(float)
    out["is_peak_hour"] = (out["order_hour"].between(12, 14) | out["order_hour"].between(19, 22)).astype(float)
    out["distance_missing_flag"] = out["distance_missing_flag"].astype(float) if "distance_missing_flag" in out.columns else out["distance_km"].isna().astype(float)
    meds = stats["medians"]
    out["distance_km"] = pd.to_numeric(out["distance_km"], errors="coerce").fillna(meds["distance_km"]).astype(float)
    rl, cl = stats["rest_lookup"], stats["cust_lookup"]
    out["cuisine"] = out["restaurant_id"].map(lambda r: rl.get(r, {}).get("cuisine", "Indian")).astype(str)
    out["rest_rating"] = out["restaurant_id"].map(lambda r: rl.get(r, {}).get("rating", meds["rest_rating"])).astype(float)
    out["rest_prep_base"] = out["restaurant_id"].map(lambda r: rl.get(r, {}).get("avg_prep_min", meds["rest_prep_base"])).astype(float)
    out["cust_orders_30d"] = out["customer_id"].map(lambda c: cl.get(c, {}).get("orders_30d", meds["cust_orders_30d"])).astype(float)
    out["cust_cancel_rate_hist"] = out["customer_id"].map(lambda c: cl.get(c, {}).get("cancel_rate_hist", meds["cust_cancel_rate_hist"])).astype(float)
    if "is_gold" not in out.columns:
        out["is_gold"] = out["customer_id"].map(lambda c: str(cl.get(c, {}).get("is_gold", "0")))
    out["is_gold"] = out["is_gold"].fillna("0").astype(str)
    out["rest_freq"] = out["restaurant_id"].map(stats["rest_counts"]).fillna(0.0).astype(float)
    out["cust_freq"] = out["customer_id"].map(stats["cust_counts"]).fillna(0.0).astype(float)
    for col in ETA_NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)
    for col in ETA_CATEGORICAL_COLS:
        out[col] = out[col].fillna("missing").astype(str)
    return out[ETA_NUMERIC_COLS + ETA_CATEGORICAL_COLS]

def make_preprocessor(stats: dict):
    feat_tf = FunctionTransformer(build_features, kw_args={"stats": stats}, validate=False)
    col_tf = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ETA_NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ETA_CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
    return feat_tf, col_tf
