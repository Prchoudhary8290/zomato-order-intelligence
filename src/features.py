import numpy as np
import pandas as pd

RESTAURANTS_PATH = "data/restaurants.csv"
PEAK_HOURS = {19, 20, 21}


def compute_restaurant_freq(train_df: pd.DataFrame) -> dict:
    counts = train_df["restaurant_id"].value_counts()
    return {int(k): int(v) for k, v in counts.items()}


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    out = df.copy()

    rest_df = pd.read_csv(RESTAURANTS_PATH)
    out = out.merge(rest_df, on="restaurant_id", how="left")

    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour.astype(int)
    out["hour"] = hour
    out["is_peak_hour"] = hour.isin(PEAK_HOURS).astype(int)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    rid_int = pd.to_numeric(out["restaurant_id"], errors="coerce").fillna(-1).astype(int)
    out["restaurant_freq"] = [int(freq_counts.get(int(r), 0)) for r in rid_int]

    weather_str = out["weather"].astype(str)
    rain_flag = weather_str.isin(["rain", "heavy_rain"]).astype(float)
    dist_num = pd.to_numeric(out["distance_km"], errors="coerce").fillna(0.0).astype(float)
    out["distance_x_rain"] = dist_num * rain_flag

    out["distance_bin"] = pd.cut(
        dist_num,
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype(str)

    return out
