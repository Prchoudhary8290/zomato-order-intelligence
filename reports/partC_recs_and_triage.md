# Part C — Stage 5: Restaurant Recommendations & Support Ticket Triage

## 1. Restaurant Recommendation Engine (`data/interactions.csv`)
Across `2,996` users and `80` restaurants (`TOP_K=5`), we built and saved (`models/recommender.joblib`):
- **Item-Based Collaborative Filtering:** Cosine similarity across restaurant rating vectors (`1,265` evaluation slots populated across sampled active users).
- **Matrix Factorization (`TruncatedSVD`):** Latent factor reconstruction (`random_state=42`) producing top-K unseen restaurant rankings (`1,265` evaluation slots populated).

## 2. Support Ticket Triage (`data/tickets.csv`)
Evaluating TF-IDF (`ngram_range=(1, 2)`, `max_features=3000`) with 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) across all `600` tickets (`account`: 97, `delivery_delay`: 96, `food_quality`: 94, `payment_failure`: 103, `refund`: 101, `wrong_item`: 109):
- `tfidf_logreg`: CV Macro F1 = `1.0000`, CV Accuracy = `1.0000`
- `tfidf_linearsvc`: CV Macro F1 = `1.0000`, CV Accuracy = `1.0000`

Selected `tfidf_logreg` (`models/ticket_triage.joblib`) and logged metrics to `experiments/experiment_log.csv` under `stage="C5_recs_triage"`.
