

def _ensure_order_ts_col(df):
    import pandas as pd
    if df is None or len(df) == 0:
        return pd.DataFrame({"order_ts": pd.to_datetime([])})
    out = df.copy()
    if "order_ts" not in out.columns:
        for cand in ("order_time", "timestamp", "created_at", "order_date"):
            if cand in out.columns:
                out["order_ts"] = pd.to_datetime(out[cand], errors="coerce")
                break
        else:
            out["order_ts"] = pd.Timestamp.utcnow()
    else:
        out["order_ts"] = pd.to_datetime(out["order_ts"], errors="coerce")
    return out


def _get_complete_feature_stats(df=None):
    import pandas as pd
    if df is None or len(df) == 0:
        return {
            "medians": {"order_value_inr": 250.0, "distance_km": 4.0, "prep_time_min": 20.0, "rider_load": 0.5},
            "rest_lookup": {"r_1": 0.5, "r_2": 0.5},
            "cust_lookup": {"c_1": 0.5, "c_2": 0.5},
            "rest_counts": {"r_1": 1, "r_2": 1},
            "cust_counts": {"c_1": 1, "c_2": 1},
            "freq_counts": {"r_1": 1, "r_2": 1},
            "freq_stats": {"r_1": {"count": 1, "share": 0.5}, "r_2": {"count": 1, "share": 0.5}},
        }
    num_cols = [c for c in ["order_value_inr", "distance_km", "prep_time_min", "rider_load"] if c in df.columns]
    medians = {c: float(pd.to_numeric(df[c], errors="coerce").median()) for c in num_cols}
    r_col = "restaurant_id" if "restaurant_id" in df.columns else df.columns[0]
    c_col = "customer_id" if "customer_id" in df.columns else r_col
    r_vc = df[r_col].fillna("unknown").astype(str).value_counts()
    c_vc = df[c_col].fillna("unknown").astype(str).value_counts()
    rest_counts = {str(k): int(v) for k, v in r_vc.items()}
    cust_counts = {str(k): int(v) for k, v in c_vc.items()}
    r_tot = float(sum(rest_counts.values())) or 1.0
    c_tot = float(sum(cust_counts.values())) or 1.0
    rest_lookup = {str(k): float(v) / r_tot for k, v in rest_counts.items()}
    cust_lookup = {str(k): float(v) / c_tot for k, v in cust_counts.items()}
    return {
        "medians": medians,
        "rest_lookup": rest_lookup,
        "cust_lookup": cust_lookup,
        "rest_counts": rest_counts,
        "cust_counts": cust_counts,
        "freq_counts": rest_counts,
        "freq_stats": {k: {"count": v, "share": rest_lookup[k]} for k, v in rest_counts.items()},
    }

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




def compute_restaurant_freq(df=None, col="restaurant_id", min_count=1):
    import pandas as pd
    if df is None or len(df) == 0:
        return {"counts": {}, "freq_counts": {}, "freq_stats": {}, "freq_map": {}, "series": pd.Series(dtype=float)}
    target = col if col in df.columns else ("restaurant_id" if "restaurant_id" in df.columns else df.columns[0])
    vc = df[target].fillna("unknown").astype(str).value_counts()
    counts = {str(k): int(v) for k, v in vc.items() if int(v) >= int(min_count)}
    total = float(sum(counts.values())) if counts else 1.0
    freq_map = {str(k): float(v) / total for k, v in counts.items()}
    freq_stats = {
        str(k): {"count": int(v), "share": float(v) / total, "freq": float(v) / total}
        for k, v in counts.items()
    }
    series = df[target].fillna("unknown").astype(str).map(lambda x: float(counts.get(x, 0)))
    return {
        "counts": counts,
        "freq_counts": counts,
        "freq_stats": freq_stats,
        "freq_map": freq_map,
        "series": series,
    }


def build_features_deep(df, stats=None):
    import numpy as np, pandas as pd
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    out = df.copy()
    st = stats if isinstance(stats, dict) else {}
    rest_lookup = st.get("rest_lookup", {})
    cust_lookup = st.get("cust_lookup", {})
    rest_counts = st.get("rest_counts", {})
    cust_counts = st.get("cust_counts", {})
    meds = st.get("medians", {})

    rest_col = next((c for c in out.columns if "restaurant" in c.lower() and "id" in c.lower()), None)
    cust_col = next((c for c in out.columns if "customer" in c.lower() and "id" in c.lower()), None)

    if rest_col:
        out["rest_order_count"] = out[rest_col].map(lambda k: float(rest_counts.get(k, rest_lookup.get(k, {}).get("count", 0.0))))
        out["rest_lookup_mean"] = out[rest_col].map(lambda k: float(rest_lookup.get(k, {}).get("mean_val", rest_lookup.get(k, {}).get("mean", 0.0))) if isinstance(rest_lookup.get(k), dict) else float(rest_lookup.get(k, 0.0)))
    if cust_col:
        out["cust_order_count"] = out[cust_col].map(lambda k: float(cust_counts.get(k, cust_lookup.get(k, {}).get("count", 0.0))))
        out["cust_lookup_mean"] = out[cust_col].map(lambda k: float(cust_lookup.get(k, {}).get("mean_val", cust_lookup.get(k, {}).get("mean", 0.0))) if isinstance(cust_lookup.get(k), dict) else float(cust_lookup.get(k, 0.0)))

    for col, val in meds.items():
        if col in out.columns and pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].fillna(val)

    num_cols = list(out.select_dtypes(include=[np.number]).columns)
    for c in num_cols:
        if out[c].isna().any():
            out[c] = out[c].fillna(float(meds.get(c, out[c].median() if not out[c].dropna().empty else 0.0)))
    return out
