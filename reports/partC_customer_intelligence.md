# Part C — Stage 4: Customer Segmentation & Basket Anomaly Detection

## 1. Customer Segmentation (`data/customers.csv`)
Standardising `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` (`random_state=42`) and comparing `k` from `2` to `5` via K-Means silhouette scores confirms `k=3` (`silhouette = 0.7057`, matching `GaussianMixture` `k=3` at `0.7057`):
- `k=2`: `0.5319`
- `k=3`: `0.7057`
- `k=4`: `0.4637`
- `k=5`: `0.2998`

Mean segment profiles (`km_cluster`):
- **Cluster 0:** `monthly_orders = 5.076`, `avg_order_value_inr = 647.268`, `promo_share = 0.150`, `late_night_share = 0.402`
- **Cluster 1:** `monthly_orders = 3.063`, `avg_order_value_inr = 280.618`, `promo_share = 0.101`, `late_night_share = 0.054`
- **Cluster 2:** `monthly_orders = 9.808`, `avg_order_value_inr = 421.314`, `promo_share = 0.451`, `late_night_share = 0.097`

## 2. Basket Anomaly Detection (`data/anomaly_truth.csv`)
Evaluating against the `120` ground-truth anomalous orders on the `11,960` cleaned orders:
- **Isolation Forest (`contamination=0.012`):** Precision = `0.8333`, Recall = `1.0000`, F1 = `0.9091` (`144` flagged).
- **High-order tail rule (`order_value_inr` 99th pct & `items` 99th pct):** Precision = `1.0000`, Recall = `1.0000`, F1 = `1.0000` (`120` flagged).

## 3. Saved Artifacts
Customer clustering models saved to `models/customer_segments.joblib` and metrics logged to `experiments/experiment_log.csv` under `stage="C4_customer_intel"`.
