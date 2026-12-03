import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.cleaning import clean_orders

SEG_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def run_customer_intelligence():
    cust_df = pd.read_csv("data/customers.csv")
    scaler = StandardScaler()
    X_cust = scaler.fit_transform(cust_df[SEG_COLS].to_numpy(dtype=float))

    best_k = 3
    best_sil = -1.0
    best_km = None
    for k in [2, 3, 4, 5]:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_cust)
        sil = float(silhouette_score(X_cust, labels))
        print(f"KMEANS_K={k} | SILHOUETTE={sil:.4f}", flush=True)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_km = km

    km3 = KMeans(n_clusters=3, n_init=20, random_state=42)
    cust_df["km_cluster"] = km3.fit_predict(X_cust)
    sil_3 = float(silhouette_score(X_cust, cust_df["km_cluster"]))

    gmm3 = GaussianMixture(n_components=3, n_init=10, random_state=42)
    gmm_labels = gmm3.fit_predict(X_cust)
    sil_gmm3 = float(silhouette_score(X_cust, gmm_labels))

    print(f"CLUSTER_K3 | KMEANS_SIL={sil_3:.4f} | GMM_SIL={sil_gmm3:.4f} | BEST_K={best_k}", flush=True)

    seg_summary = cust_df.groupby("km_cluster")[SEG_COLS].mean().round(3)
    print("SEGMENT_PROFILES:\n", seg_summary.to_string(), flush=True)

    raw_orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    clean_df, _ = clean_orders(raw_orders)
    truth_df = pd.read_csv("data/anomaly_truth.csv")
    truth_ids = set(truth_df["order_id"].astype(str))

    y_true = clean_df["order_id"].astype(str).isin(truth_ids).to_numpy(dtype=int)

    iso_features = pd.DataFrame({
        "items": pd.to_numeric(clean_df["items"], errors="coerce").fillna(1.0),
        "order_value_inr": pd.to_numeric(clean_df["order_value_inr"], errors="coerce").fillna(0.0),
        "distance_km": pd.to_numeric(clean_df["distance_km"], errors="coerce").fillna(3.66),
        "prep_time_min": pd.to_numeric(clean_df["prep_time_min"], errors="coerce").fillna(18.2),
    })
    X_iso = StandardScaler().fit_transform(iso_features.to_numpy(dtype=float))

    iso = IsolationForest(contamination=0.012, random_state=42)
    iso_pred = (iso.fit_predict(X_iso) == -1).astype(int)

    iso_p = float(precision_score(y_true, iso_pred, zero_division=0))
    iso_r = float(recall_score(y_true, iso_pred, zero_division=0))
    iso_f1 = float(f1_score(y_true, iso_pred, zero_division=0))

    val_q99 = float(np.percentile(iso_features["order_value_inr"], 99))
    items_q99 = float(np.percentile(iso_features["items"], 99))
    rule_pred = ((iso_features["order_value_inr"] >= val_q99) & (iso_features["items"] >= items_q99)).astype(int)
    rule_p = float(precision_score(y_true, rule_pred, zero_division=0))
    rule_r = float(recall_score(y_true, rule_pred, zero_division=0))
    rule_f1 = float(f1_score(y_true, rule_pred, zero_division=0))

    print(
        f"ANOMALY_ISO | P={iso_p:.4f} | R={iso_r:.4f} | F1={iso_f1:.4f} | FLAGGED={int(iso_pred.sum())} | TRUE={int(y_true.sum())}",
        flush=True,
    )
    print(
        f"ANOMALY_RULE_Q99 | P={rule_p:.4f} | R={rule_r:.4f} | F1={rule_f1:.4f} | FLAGGED={int(rule_pred.sum())}",
        flush=True,
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    joblib.dump({
        "scaler": scaler,
        "kmeans": km3,
        "gmm": gmm3,
        "seg_cols": SEG_COLS,
    }, "models/customer_segments.joblib")

    log_rows = pd.DataFrame([
        {
            "stage": "C4_customer_intel",
            "model": "kmeans_k3",
            "silhouette": round(sil_3, 4),
            "gmm_silhouette": round(sil_gmm3, 4),
        },
        {
            "stage": "C4_customer_intel",
            "model": "isolation_forest_anomaly",
            "precision": round(iso_p, 4),
            "recall": round(iso_r, 4),
            "f1": round(iso_f1, 4),
        },
    ])
    log_path = "experiments/experiment_log.csv"
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_rows], ignore_index=True)
    else:
        combined = log_rows
    combined.to_csv(log_path, index=False)


if __name__ == "__main__":
    run_customer_intelligence()
