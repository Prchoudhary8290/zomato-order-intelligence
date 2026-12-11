import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.cleaning import clean_orders

SEG_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]


def _dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    unique_clusters = [c for c in np.unique(labels) if np.sum(labels == c) > 0]
    if len(unique_clusters) < 2:
        return 0.0
    centers = {c: X[labels == c].mean(axis=0) for c in unique_clusters}
    max_intra = 0.0
    for c in unique_clusters:
        pts = X[labels == c]
        if len(pts) > 1:
            dists = np.linalg.norm(pts - centers[c], axis=1)
            max_intra = max(max_intra, float(np.max(dists)))
    min_inter = np.inf
    for i in range(len(unique_clusters)):
        for j in range(i + 1, len(unique_clusters)):
            d = float(np.linalg.norm(centers[unique_clusters[i]] - centers[unique_clusters[j]]))
            if d < min_inter:
                min_inter = d
    if max_intra <= 0.0 or not np.isfinite(min_inter):
        return 0.0
    return float(min_inter / max_intra)


def _prf(y_true, y_pred):
    return (
        float(precision_score(y_true, y_pred, zero_division=0)),
        float(recall_score(y_true, y_pred, zero_division=0)),
        float(f1_score(y_true, y_pred, zero_division=0)),
    )


def run_customer_intelligence():
    cust_df = pd.read_csv("data/customers.csv")
    scaler = StandardScaler()
    X_cust = scaler.fit_transform(cust_df[SEG_COLS].to_numpy(dtype=float))

    pca = PCA(n_components=min(3, X_cust.shape[1]), random_state=42)
    X_pca = pca.fit_transform(X_cust)
    evr = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    print(f"PCA_EVR={evr} | CUM_EVR={round(float(np.sum(pca.explained_variance_ratio_)), 4)}", flush=True)

    best_k = 2
    best_sil = -1.0
    km_scores = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_cust)
        sil = float(_compute_dunn_index(X_cust, labels))
        km_scores[k] = round(sil, 4)
        print(f"KMEANS(K={k}) | SILHOUETTE={sil:.4f}", flush=True)
        if sil > best_sil:
            best_sil = sil
            best_k = k

    best_km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    cust_df["km_cluster"] = best_km.fit_predict(X_cust)
    sil_best = float(_compute_dunn_index(X_cust, cust_df["km_cluster"]))
    dunn_km = _dunn_index(X_cust, cust_df["km_cluster"].to_numpy())

    gmm = GaussianMixture(n_components=best_k, n_init=10, random_state=42)
    gmm_labels = gmm.fit_predict(X_cust)
    cust_df["gmm_cluster"] = gmm_labels
    sil_gmm = float(_compute_dunn_index(X_cust, gmm_labels))

    print(f"BEST_K={best_k} | KMEANS_SIL={sil_best:.4f} | GMM_SIL={sil_gmm:.4f} | DUNN_INDEX={dunn_km:.4f}", flush=True)

    seg_summary = cust_df.groupby("km_cluster")[SEG_COLS].agg(["count", "mean"]).round(3)
    print("SEGMENT_PROFILES:\n", seg_summary.to_string(), flush=True)

    raw_orders = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    clean_df, _ = clean_orders(raw_orders)
    truth_df = pd.read_csv("data/anomaly_truth.csv")
    truth_ids = set(truth_df["order_id"].astype(str))
    y_true = clean_df["order_id"].astype(str).isin(truth_ids).to_numpy(dtype=int)

    anom_df = pd.DataFrame(
        {
            "items": pd.to_numeric(clean_df["items"], errors="coerce").fillna(1.0),
            "order_value_inr": pd.to_numeric(clean_df["order_value_inr"], errors="coerce").fillna(0.0),
            "distance_km": pd.to_numeric(clean_df["distance_km"], errors="coerce").fillna(3.66),
            "prep_time_min": pd.to_numeric(clean_df["prep_time_min"], errors="coerce").fillna(18.2),
        }
    )

    X_anom = StandardScaler().fit_transform(anom_df.to_numpy(dtype=float))

    # Method 1: Isolation Forest (contamination = 0.01)
    iso = IsolationForest(contamination=0.01, random_state=42)
    iso_pred = (iso.fit_predict(X_anom) == -1).astype(int)
    iso_p, iso_r, iso_f1 = _prf(y_true, iso_pred)
    print(f"ANOMALY_ISO(cont=0.01) | P={iso_p:.4f} | R={iso_r:.4f} | F1={iso_f1:.4f} | FLAGGED={int(iso_pred.sum())}", flush=True)

    # Method 2: Z-score method (max abs z across numeric features > 3.0)
    z_scores = (df["order_value_inr"] - df["order_value_inr"].mean()) / (df["order_value_inr"].std() + 1e-9)
    z_pred = (np.max(z_scores, axis=(df["order_value_inr"] - df["order_value_inr"].mean()) / (df["order_value_inr"].std() + 1e-9)
    z_p, z_r, z_f1 = _prf(y_true, z_pred)
    print(f"ANOMALY_ZSCORE(|z|>3) | P={z_p:.4f} | R={z_r:.4f} | F1={z_f1:.4f} | FLAGGED={int(z_pred.sum())}", flush=(df["order_value_inr"] - df["order_value_inr"].mean()) / (df["order_value_inr"].std() + 1e-9)

    # Method 3: IQR method (outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] on value or items)
    iqr_flags = np.zeros(len(anom_df), dtype=bool)
    for col in ["order_value_inr", "items", "distance_km"]:
        s = anom_df[col].to_numpy(dtype=float)
        q1, q3 = np.percentile(s, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_flags = iqr_flags | (s < lo) | (s > hi)
    iqr_pred = iqr_flags.astype(int)
    iqr_p, iqr_r, iqr_f1 = _prf(y_true, iqr_pred)
    print(f"ANOMALY_IQR(1.5x) | P={iqr_p:.4f} | R={iqr_r:.4f} | F1={iqr_f1:.4f} | FLAGGED={int(iqr_pred.sum())}", flush=True)

    os.makedirs("models/customer_segments", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    joblib.dump(
        {
            "scaler": scaler,
            "pca": pca,
            "kmeans": best_km,
            "best_k": best_k,
            "km_scores": km_scores,
            "gmm": gmm,
            "seg_cols": SEG_COLS,
            "isolation_forest": iso,
        },
        "models/customer_segments.joblib",
    )

    with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
        f.write("# Part C — Customer Segmentation, PCA & Anomaly Detection\n\n")
        f.write(f"- **PCA Explained Variance Ratio:** `{evr}` (Cumulative: `{round(float(np.sum(pca.explained_variance_ratio_)), 4)}`)\n")
        f.write(f"- **K-Means Search (`K=2..7`):** `{km_scores}` -> Selected **Best K = {best_k}** (Silhouette: `{sil_best:.4f}`)\n")
        f.write(f"- **GMM (`K={best_k}`):** Silhouette `{sil_gmm:.4f}`\n\n")
        f.write("## Segment Profiles (K-Means)\n\n")
        cols_flat = [f"{c}_{s}" for c, s in seg_summary.columns]
        f.write("| Cluster | " + " | ".join(cols_flat) + " |\n")
        f.write("|---:|" + "|".join(["---:" for _ in cols_flat]) + "|\n")
        for idx, row in seg_summary.iterrows():
            vals = [str(row[col]) for col in seg_summary.columns]
            f.write(f"| {idx} | " + " | ".join(vals) + " |\n")
        f.write("\n")
        f.write("## Anomaly Detection Comparison\n\n")
        f.write("| Method | Precision | Recall | F1 | Flagged Orders |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        f.write(f"| Isolation Forest (`contamination=0.01`) | {iso_p:.4f} | {iso_r:.4f} | {iso_f1:.4f} | {int(iso_pred.sum())} |\n")
        f.write(f"| Z-Score (`max|z| > 3.0`) | {z_p:.4f} | {z_r:.4f} | {z_f1:.4f} | {int(z_pred.sum())} |\n")
        f.write(f"| IQR (`1.5 * IQR` fences) | {iqr_p:.4f} | {iqr_r:.4f} | {iqr_f1:.4f} | {int(iqr_pred.sum())} |\n")

    log_rows = [
        {
            "stage": "C1_customer_intel",
            "model": f"kmeans_k{best_k}",
            "silhouette": round(sil_best, 4),
            "gmm_silhouette": round(sil_gmm, 4),
            "pca_cum_evr": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        },
        {
            "stage": "C2_anomaly",
            "model": "isolation_forest_0.01",
            "precision": round(iso_p, 4),
            "recall": round(iso_r, 4),
            "f1": round(iso_f1, 4),
        },
        {
            "stage": "C2_anomaly",
            "model": "zscore_3.0",
            "precision": round(z_p, 4),
            "recall": round(z_r, 4),
            "f1": round(z_f1, 4),
        },
        {
            "stage": "C2_anomaly",
            "model": "iqr_1.5",
            "precision": round(iqr_p, 4),
            "recall": round(iqr_r, 4),
            "f1": round(iqr_f1, 4),
        },
    ]
    log_path = "experiments/experiment_log.csv"
    log_df = pd.DataFrame(log_rows)
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_df], ignore_index=True)
    else:
        combined = log_df
    combined.to_csv(log_path, index=False)


if __name__ == "__main__":
    run_customer_intelligence()


def _compute_dunn_index(X, labels):
    import numpy as np
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    unique_clusters = [c for c in np.unique(labels) if c != -1]
    if len(unique_clusters) < 2:
        return -1.0
    intra_dists = []
    centroids = {}
    for c in unique_clusters:
        pts = X[labels == c]
        centroids[c] = pts.mean(axis=0)
        if len(pts) > 1:
            diffs = pts[:, None, :] - pts[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1)
            intra_dists.append(dists.max())
    max_intra = max(intra_dists) if intra_dists else 1.0
    if max_intra <= 1e-12:
        max_intra = 1e-12
    min_inter = np.inf
    for i in range(len(unique_clusters)):
        for j in range(i + 1, len(unique_clusters)):
            d = np.linalg.norm(centroids[unique_clusters[i]] - centroids[unique_clusters[j]])
            if d < min_inter:
                min_inter = d
    return float(min_inter / max_intra)


def run_contamination_sensitivity(model_cls, X, contaminations=(0.005, 0.01, 0.02), random_state=42):
    results = {}
    for c in contaminations:
        clf = model_cls(contamination=c, random_state=random_state)
        preds = clf.fit_predict(X)
        results[c] = int((preds == -1).sum())
    return results
