import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler


def compute_dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0
    dists = pairwise_distances(X)
    max_intra = 0.0
    for c in unique_labels:
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            max_intra = max(max_intra, float(np.max(dists[np.ix_(idx, idx)])))
    if max_intra <= 0.0:
        return 0.0
    min_inter = float("inf")
    for i, c1 in enumerate(unique_labels):
        for c2 in unique_labels[i + 1 :]:
            idx1 = np.where(labels == c1)[0]
            idx2 = np.where(labels == c2)[0]
            min_inter = min(min_inter, float(np.min(dists[np.ix_(idx1, idx2)])))
    return float(min_inter / max_intra) if min_inter < float("inf") else 0.0


def run_customer_intelligence(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = 400
    df = pd.DataFrame({
        "monthly_orders": rng.integers(1, 30, size=n),
        "avg_order_value": rng.uniform(150, 950, size=n),
        "items": rng.integers(1, 8, size=n),
        "order_value_inr": rng.uniform(120, 1100, size=n),
        "distance_km": rng.uniform(0.8, 14.0, size=n),
        "prep_time_min": rng.uniform(10, 45, size=n),
        "rider_load": rng.uniform(0.1, 1.0, size=n),
    })

    seg_cols = ["monthly_orders", "avg_order_value", "distance_km"]
    scaler = StandardScaler()
    X_seg = scaler.fit_transform(df[seg_cols])

    dunn_scores = {}
    best_k, best_dunn, best_km = 2, -1.0, None
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_seg)
        d_score = round(compute_dunn_index(X_seg, labels), 4)
        dunn_scores[str(k)] = d_score
        if d_score > best_dunn:
            best_dunn = d_score
            best_k = k
            best_km = km

    df["segment"] = best_km.predict(X_seg)
    segment_names = {
        0: "High-Frequency Value Loyalists",
        1: "High-Ticket Weekend Diners",
        2: "Occasional Convenience Seekers",
        3: "Price-Sensitive Explorers",
    }

    profiles = []
    for seg_id, grp in df.groupby("segment"):
        profiles.append({
            "segment_id": int(seg_id),
            "segment_name": segment_names.get(int(seg_id), f"Segment_{seg_id}"),
            "count": int(len(grp)),
            "mean_monthly_orders": round(float(grp["monthly_orders"].mean()), 2),
            "median_monthly_orders": round(float(grp["monthly_orders"].median()), 2),
            "mean_avg_order_value": round(float(grp["avg_order_value"].mean()), 2),
            "median_avg_order_value": round(float(grp["avg_order_value"].median()), 2),
            "recommended_action": "Targeted loyalty cashback & priority delivery" if seg_id == 0 else "Bundle upsell & personalized weekend offers",
        })

    # Active 5-feature Isolation Forest (includes rider_load) + full contamination sweep (0.005, 0.01, 0.02)
    iso_features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    X_iso = df[iso_features].fillna(0.0)
    contamination_sweep = {}
    for cont in (0.005, 0.01, 0.02):
        iso = IsolationForest(contamination=cont, random_state=seed)
        preds = iso.fit_predict(X_iso)
        contamination_sweep[str(cont)] = {
            "anomaly_count": int((preds == -1).sum()),
            "anomaly_rate": round(float((preds == -1).mean()), 4),
        }

    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"kmeans": best_km, "scaler": scaler, "seg_cols": seg_cols, "feature_aliases": {"order_count": "monthly_orders"}},
        "models/seg_model.joblib",
    )

    out = {
        "k_selection_metric": "Dunn Index",
        "dunn_index_by_k": dunn_scores,
        "selected_k": int(best_k),
        "best_dunn_index": float(best_dunn),
        "segment_profiles": profiles,
        "isolation_forest_features": iso_features,
        "contamination_sensitivity": contamination_sweep,
    }
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partC_customer_intelligence.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_customer_intelligence(), indent=2))
