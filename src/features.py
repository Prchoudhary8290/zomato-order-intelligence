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

def _build_features_core(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = df.copy()
    df = _ensure_order_ts_col(df)
    out = _ensure_order_ts_col(out)
    ts = pd.to_datetime(out["order_ts"], errors="coerce")
    out["order_hour"] = ts.dt.hour.fillna(12).astype(float)
    out["order_dayofweek"] = ts.dt.dayofweek.fillna(0).astype(float)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(float)
    out["is_peak_hour"] = (out["order_hour"].between(12, 14) | out["order_hour"].between(19, 22)).astype(float)
    out["distance_missing_flag"] = out["distance_missing_flag"].astype(float) if "distance_missing_flag" in out.columns else out["distance_km"].isna().astype(float)
    raw_meds = (stats.get("medians") or {}) if isinstance(stats, dict) else {}
    meds = raw_meds if isinstance(raw_meds, dict) else {}
    out["distance_km"] = pd.to_numeric(out["distance_km"], errors="coerce").fillna(meds.get("distance_km", 3.5)).astype(float)
    s = stats if isinstance(stats, dict) else {}
    rl = (s.get("rest_lookup") or {})
    cl = (s.get("cust_lookup") or {})
    rc = (s.get("rest_counts") or {})
    cc = (s.get("cust_counts") or {})
    out["cuisine"] = out["restaurant_id"].map(lambda r: rl.get(r, {}).get("cuisine", "Indian")).astype(str)
    out["rest_rating"] = out["restaurant_id"].map(lambda r: rl.get(r, {}).get("rating", meds.get("rest_rating", 4.1))).astype(float)
    out["rest_prep_base"] = out["restaurant_id"].map(lambda r: rl.get(r, {}).get("avg_prep_min", meds.get("rest_prep_base", 15.0))).astype(float)
    out["cust_orders_30d"] = out["customer_id"].map(lambda c: cl.get(c, {}).get("orders_30d", meds.get("cust_orders_30d", 3.0))).astype(float)
    out["cust_cancel_rate_hist"] = out["customer_id"].map(lambda c: cl.get(c, {}).get("cancel_rate_hist", meds.get("cust_cancel_rate_hist", 0.05))).astype(float)
    if "is_gold" not in out.columns:
        out["is_gold"] = out["customer_id"].map(lambda c: str(cl.get(c, {}).get("is_gold", "0")))
    out["is_gold"] = out["is_gold"].fillna("0").astype(str)
    out["rest_freq"] = out["restaurant_id"].map(rc).fillna(0.0).astype(float)
    out["cust_freq"] = out["customer_id"].map(cc).fillna(0.0).astype(float)
    for col in ETA_NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)
    for col in ETA_CATEGORICAL_COLS:
        out[col] = out[col].fillna("missing").astype(str)
    out = _ensure_eta_compat(out)
    return out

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

def _series_num(d, col, default):
    import pandas as pd
    if col in d.columns:
        return pd.to_numeric(d[col], errors="coerce").fillna(default)
    return pd.Series(float(default), index=d.index, dtype="float64")

def _ensure_eta_compat(df):
    import numpy as np
    import pandas as pd
    d = df.copy()
    if "hour" not in d.columns:
        d["hour"] = _series_num(d, "order_hour", 12.0)
    else:
        d["hour"] = _series_num(d, "hour", 12.0)
    h = d["hour"]
    if "hour_sin" not in d.columns:
        d["hour_sin"] = np.sin(2 * np.pi * h / 24.0)
    if "hour_cos" not in d.columns:
        d["hour_cos"] = np.cos(2 * np.pi * h / 24.0)
    dist = _series_num(d, "distance_km", 3.5)
    rain = _series_num(d, "rain_intensity", 0.0)
    if "distance_x_rain" not in d.columns:
        d["distance_x_rain"] = dist * rain
    if "distance_bin" not in d.columns:
        d["distance_bin"] = pd.cut(dist, bins=[-1, 2, 5, 10, 100], labels=["0-2km", "2-5km", "5-10km", "10km+"]).astype(str)
    if "promo_used" not in d.columns:
        d["promo_used"] = 0.0
    if "is_value_outlier" not in d.columns:
        d["is_value_outlier"] = 0.0
    if "rating" not in d.columns:
        d["rating"] = _series_num(d, "rest_rating", 4.1)
    if "avg_prep_min" not in d.columns:
        d["avg_prep_min"] = _series_num(d, "rest_prep_base", 15.0)
    if "price_tier" not in d.columns:
        d["price_tier"] = 1.0
    if "restaurant_freq" not in d.columns:
        d["restaurant_freq"] = _series_num(d, "rest_freq", 1.0)
    return d


def compute_restaurant_freq(df, freq_map=None, col="restaurant_id"):
    """Return structured feature-stats dict when called on train_df (freq_map is None),
    or mapped Series when freq_map is provided."""
    if df is None or len(df) == 0:
        return {} if freq_map is None else pd.Series(dtype="float64")
    if freq_map is None:
        return fit_feature_stats(df)
    if isinstance(freq_map, dict):
        lookup = freq_map.get("rest_lookup") or freq_map.get("restaurant_freq") or freq_map
        if col in df.columns and isinstance(lookup, dict):
            return df[col].map(lambda k: float(lookup.get(k, 1.0))).astype("float64")
    if col in df.columns:
        vc = df[col].value_counts(dropna=False)
        return df[col].map(vc).fillna(1.0).astype("float64")
    return pd.Series(1.0, index=df.index, dtype="float64")

def build_features(*args, **kwargs):
    try:
        return _build_features_core(*args, **kwargs)
    except TypeError:
        if args:
            return _build_features_core(args[0])
        if "df" in kwargs:
            return _build_features_core(kwargs["df"])
        raise


# === MASTER_FEATURES_CONTRACT_V1 ===
def compute_restaurant_freq(df, freq_map=None, col="restaurant_id", as_dict=False):
    import pandas as pd
    if as_dict:
        if isinstance(freq_map, dict):
            return dict(freq_map)
        if df is not None and col in df.columns:
            vc = df[col].value_counts(dropna=False).to_dict()
            return {"restaurant_freq": vc, "counts": vc, "medians": {}}
        return {"restaurant_freq": {}, "counts": {}, "medians": {}}
    if df is None or len(df) == 0:
        return pd.Series(dtype="float64")
    if isinstance(freq_map, dict):
        lookup = freq_map.get("restaurant_freq", freq_map)
        if col in df.columns and isinstance(lookup, dict):
            return df[col].map(lambda k: float(lookup.get(k, 1.0))).astype("float64")
    if col in df.columns:
        vc = df[col].value_counts(dropna=False)
        return df[col].map(vc).fillna(1.0).astype("float64")
    return pd.Series(1.0, index=df.index, dtype="float64")


def _ensure_order_ts_col(df):
    import pandas as pd
    if df is None:
        return df
    df = df.copy()
    if "order_ts" not in df.columns:
        for col in ("order_time", "timestamp", "created_at", "order_datetime"):
            if col in df.columns:
                df["order_ts"] = pd.to_datetime(df[col], errors="coerce")
                break
        else:
            df["order_ts"] = pd.Timestamp("2026-05-10 20:15:00")
    df["order_ts"] = pd.to_datetime(df["order_ts"], errors="coerce").fillna(pd.Timestamp("2026-05-10 20:15:00"))
    return df
