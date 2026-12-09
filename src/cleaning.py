import numpy as np
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def _count_missing(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


def clean_orders(raw_path: str = "data/orders.csv"):
    """Load raw orders and apply the 4 cleaning steps in exact rubric order."""
    if isinstance(raw_path, pd.DataFrame):
        df = raw_path.copy()
    else:
        df = pd.read_csv(raw_path, keep_default_na=False, na_values=[""])
    audit_steps = [
        {"step": "Raw loaded", "rows": len(df), "missing_cells": _count_missing(df)}
    ]

    # Step 1: remove exact duplicate rows, keeping first occurrence
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    audit_steps.append(
        {"step": "Cleaning step 1 (drop exact duplicates)", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    # Step 2: standardise strings, city title case, Bangalore -> Bengaluru, "NA" -> np.nan
    df["city"] = df["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].astype(str).str.strip().replace({"NA": np.nan, "": np.nan})
    df["payment_mode"] = df["payment_mode"].astype(str).str.strip().str.lower()
    audit_steps.append(
        {"step": "Cleaning step 2 (standardise strings & NA)", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    # Step 3: parse order_value_inr to float and order_ts with explicit formats
    val_str = df["order_value_inr"].astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip()
    df["order_value_inr"] = val_str.astype(float)

    ts_raw = df["order_ts"].astype(str).str.strip()
    is_slash = ts_raw.str.contains("/", regex=False)
    parsed_ts = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed_ts.loc[~is_slash] = pd.to_datetime(ts_raw.loc[~is_slash], format="%Y-%m-%d %H:%M")
    parsed_ts.loc[is_slash] = pd.to_datetime(ts_raw.loc[is_slash], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed_ts

    for col in ["items", "distance_km", "prep_time_min", "rider_load", "delivery_time_min", "cancelled", "promo_used", "refund_issued"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    audit_steps.append(
        {"step": "Cleaning step 3 (parse types & timestamps)", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    # Step 4: remove impossible values (items == 0 and negative distance_km)
    df = df[(df["items"] > 0) & (df["distance_km"].isna() | (df["distance_km"] > 0))].reset_index(drop=True)
    audit_steps.append(
        {"step": "Cleaning step 4 (remove impossible values)", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    # Task 3 assertions
    assert df.duplicated().sum() == 0, "Duplicate rows remain!"
    assert set(df["city"].unique()) == VALID_CITIES, f"Unexpected cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "Items < 1 found!"
    assert (df["distance_km"].dropna() > 0).all(), "Non-positive distance_km found!"
    assert df["order_ts"].notna().all(), "Unparsed order_ts found!"
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all() and (
        df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")
    ).all(), "order_ts out of expected window!"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric!"

    return df, audit_steps


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Compute IQR fences on training set only and add is_value_outlier (0/1) to both."""
    train = train.copy()
    test = test.copy()
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train["is_value_outlier"] = ((train["order_value_inr"] < lower) | (train["order_value_inr"] > upper)).astype(int)
    test["is_value_outlier"] = ((test["order_value_inr"] < lower) | (test["order_value_inr"] > upper)).astype(int)

    stats = {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_fence": float(lower),
        "upper_fence": float(upper),
        "train_outliers": int(train["is_value_outlier"].sum()),
        "test_outliers": int(test["is_value_outlier"].sum()),
    }
    return train, test, stats


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Impute numeric medians and weather mode learned on training set only."""
    train_imp = train.copy()
    test_imp = test.copy()

    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    fill_values = {}
    for col in num_cols:
        med = float(train_imp[col].median())
        fill_values[col] = med
        train_imp[col] = train_imp[col].fillna(med)
        test_imp[col] = test_imp[col].fillna(med)

    weather_mode = str(train_imp["weather"].mode()[0])
    fill_values["weather"] = weather_mode
    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert train_imp.isna().sum().sum() == 0, "Missing values remain in train_imputed!"
    assert test_imp.isna().sum().sum() == 0, "Missing values remain in test_imputed!"
    return train_imp, test_imp, fill_values
