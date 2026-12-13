import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUM_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
CAT_COLS = ["city", "weather", "payment_mode"]
ENGINEERED_NUM_COLS = NUM_COLS + [
    "est_travel_min", "base_total_min", "value_per_item",
    "load_x_distance", "prep_x_log_items", "high_rider_load", "weather_severity"
]

class OrderFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        for col in NUM_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        weather_map = {"clear": 0.0, "cloudy": 0.3, "rain": 1.0, "storm": 1.5, "fog": 0.8}
        w_sev = df["weather"].astype(str).str.lower().map(weather_map).fillna(0.2)
        df["est_travel_min"] = df["distance_km"] * (2.6 + 0.85 * df["rider_load"])
        df["base_total_min"] = df["prep_time_min"] + df["est_travel_min"]
        df["value_per_item"] = df["order_value_inr"] / np.maximum(df["items"], 1.0)
        df["load_x_distance"] = df["rider_load"] * df["distance_km"]
        df["prep_x_log_items"] = df["prep_time_min"] * np.log1p(np.maximum(df["items"], 0.0))
        df["high_rider_load"] = (df["rider_load"] > 1.3).astype(float)
        df["weather_severity"] = w_sev
        return df[ENGINEERED_NUM_COLS + CAT_COLS]
