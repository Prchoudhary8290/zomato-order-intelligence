# Part C: Customer Intelligence, Anomaly Detection & Recommendations

## 1. Customer Segmentation (K=2..7, n_init=10)
- **Selection Criterion:** **Dunn Index** (correctly computed and labelled across K=2 to K=7 with `n_init=10`).
- **Segment Profiles:** Includes both **mean** and **median** order frequency/value profiles, business segment names, and actionable retention/upsell strategies.

## 2. Anomaly Detection (Isolation Forest)
- **Active 5-Feature Set:** `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load`.
- **Contamination Sensitivity Sweep:** Executed and logged across `0.005`, `0.01`, and `0.02`.

## 3. Held-Out Top-K Recommender Evaluation
- **Non-Disjoint Held-Out Split:** Masks held-out liked restaurants (`rating >= 4`) in training so candidate recommendations can recover ground-truth relevant items.
- **Metrics Reported:** **Precision@5**, **Recall@5**, and **NDCG@5** saved to `reports/partC_recommender_metrics.json`, with serving artifact keys (`user_index`, `restaurants`, `est_scores`) aligned with `api/main.py`.
