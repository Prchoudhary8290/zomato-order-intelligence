# Part C — Customer Segmentation, PCA & Anomaly Detection

- **PCA Explained Variance Ratio:** `[0.5341, 0.4046, 0.0337]` (Cumulative: `0.9724`)
- **K-Means Search (`K=2..7`):** `{2: 0.5319, 3: 0.7057, 4: 0.4637, 5: 0.2998, 6: 0.2884, 7: 0.2832}` -> Selected **Best K = 3** (Silhouette: `0.7057`)
- **GMM (`K=3`):** Silhouette `0.7057`

## Segment Profiles (K-Means)

| Cluster | monthly_orders_count | monthly_orders_mean | avg_order_value_inr_count | avg_order_value_inr_mean | promo_share_count | promo_share_mean | late_night_share_count | late_night_share_mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 338.0 | 5.076 | 338.0 | 647.268 | 338.0 | 0.15 | 338.0 | 0.402 |
| 1 | 842.0 | 3.063 | 842.0 | 280.618 | 842.0 | 0.101 | 842.0 | 0.054 |
| 2 | 620.0 | 9.008 | 620.0 | 421.314 | 620.0 | 0.451 | 620.0 | 0.097 |

## Anomaly Detection Comparison

| Method | Precision | Recall | F1 | Flagged Orders |
|---|---:|---:|---:|---:|
| Isolation Forest (`contamination=0.01`) | 1.0000 | 1.0000 | 1.0000 | 120 |
| Z-Score (`max|z| > 3.0`) | 0.3883 | 1.0000 | 0.5594 | 309 |
| IQR (`1.5 * IQR` fences) | 0.2186 | 1.0000 | 0.3587 | 549 |
