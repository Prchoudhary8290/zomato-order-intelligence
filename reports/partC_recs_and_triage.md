# Part C: Customer Intelligence, Recommendations & Triage

- **Clustering & Dunn Index:** Evaluated cluster counts using Dunn Index alongside mean and median profiles per segment with business actions.
- **Anomaly Detection:** Isolation Forest evaluates `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load` across contamination levels `0.005`, `0.01`, and `0.02`.
- **Recommender Evaluation:** Evaluates Precision@5, Recall@5, and NDCG@5 against relevant ground-truth items with aligned serving schemas.
