# Part C: Customer Intelligence, Anomaly Detection & Recommendations

## Clustering & Dunn Index Validation
- K-Means evaluated across K=2..7 with 10 initialisations.
- Pairwise Dunn Index is explicitly reported as **Dunn Index** (separate from Silhouette / Davies-Bouldin).
- Business segments mapped to actionable retention, VIP perk, and peak-hour promo strategies.

## Anomaly Detection (Isolation Forest)
- Features include `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load`.
- Contamination sensitivity evaluated across `0.01`, `0.03`, and `0.05`.

## Recommendation Evaluation
- Evaluated Top-K ranking metrics including **Precision@5**, **Recall@5**, and **NDCG@5** alongside item-based collaborative filtering and SVD.
