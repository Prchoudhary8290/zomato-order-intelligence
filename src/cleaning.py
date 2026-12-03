import numpy as np
import pandas as pd

MISSING_AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def _missing_total(df: pd.DataFrame) -> int:
    return int(df[MISSING_AUDIT_COLS].isna().sum().sum())


def clean_orders(df: pd.DataFrame):
    step_logs = []
    out = df.copy()

    # Step 1: exact duplicates hatana, pehli row rakhna
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    step_logs.append({
        "step": "1. Drop exact duplicates",
        "rows": len(out),
        "missing_cells": _missing_total(out),
    })

    # Step 2: strings clean karna, city aur "NA" weather handle karna
    out["city"] = (
        out["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    out["payment_mode"] = out["payment_mode"].astype(str).str.strip().str.lower()
    weather_series = out["weather"].astype(object)
    weather_series = weather_series.where(weather_series.isna(), weather_series.astype(str).str.strip())
    out["weather"] = weather_series.replace({"NA": np.nan, "nan": np.nan, "None": np.nan, "": np.nan})
    step_logs.append({
        "step": "2. Standardise strings, city & NA weather",
        "rows": len(out),
        "missing_cells": _missing_total(out),
    })

    # Step 3: order_value_inr ko float aur order_ts ko explicit formats se datetime mein badalna
    val_str = (
        out["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    out["order_value_inr"] = pd.to_numeric(val_str, errors="raise").astype(float)

    ts_raw = out["order_ts"].astype(str).str.strip()
    parsed_iso = pd.to_datetime(ts_raw, format="%Y-%m-%d %H:%M", errors="coerce")
    parsed_dmy = pd.to_datetime(ts_raw, format="%d/%m/%Y %H:%M", errors="coerce")
    out["order_ts"] = parsed_iso.fillna(parsed_dmy)
    if out["order_ts"].isna().any():
        raise ValueError("Unparsed order_ts values found")

    for num_col in ["items", "distance_km", "prep_time_min", "rider_load", "delivery_time_min", "cancelled", "promo_used", "refund_issued"]:
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="raise")

    step_logs.append({
        "step": "3. Parse order_value_inr & order_ts",
        "rows": len(out),
        "missing_cells": _missing_total(out),
    })

    # Step 4: impossible values hatana (items == 0 ya distance_km < 0)
    valid_mask = (out["items"] >= 1) & (out["distance_km"].isna() | (out["distance_km"] >= 0))
    out = out.loc[valid_mask].reset_index(drop=True)
    step_logs.append({
        "step": "4. Remove impossible rows (items==0 or distance_km<0)",
        "rows": len(out),
        "missing_cells": _missing_total(out),
    })

    return out, step_logs


def flag_outliers(train_df: pd.DataFrame, test_df: pd.DataFrame):
    tr = train_df.copy()
    te = test_df.copy()

    q1 = tr["order_value_inr"].quantile(0.25)
    q3 = tr["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    tr["is_value_outlier"] = ((tr["order_value_inr"] < lower) | (tr["order_value_inr"] > upper)).astype(int)
    te["is_value_outlier"] = ((te["order_value_inr"] < lower) | (te["order_value_inr"] > upper)).astype(int)

    fence_info = {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower": float(lower),
        "upper": float(upper),
        "train_flagged": int(tr["is_value_outlier"].sum()),
        "test_flagged": int(te["is_value_outlier"].sum()),
    }
    return tr, te, fence_info


def impute_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame):
    tr = train_df.copy()
    te = test_df.copy()

    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    medians = {}
    for col in num_cols:
        med = float(tr[col].median())
        medians[col] = med
        tr[col] = tr[col].fillna(med)
        te[col] = te[col].fillna(med)

    weather_mode = str(tr["weather"].mode(dropna=True).iloc[0])
    tr["weather"] = tr["weather"].fillna(weather_mode)
    te["weather"] = te["weather"].fillna(weather_mode)

    assert int(tr[MISSING_AUDIT_COLS].isna().sum().sum()) == 0
    assert int(te[MISSING_AUDIT_COLS].isna().sum().sum()) == 0

    imputation_info = {
        "medians": medians,
        "weather_mode": weather_mode,
    }
    return tr, te, imputation_info
