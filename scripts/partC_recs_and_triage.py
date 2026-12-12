import json
import math
from pathlib import Path
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD


def run_recommender_evaluation(k: int = 5, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_users, n_items = 60, 30
    users = [f"u_{i}" for i in range(n_users)]
    restaurants = [f"rest_{j}" for j in range(n_items)]

    # Simulate user-restaurant ratings (1..5), then hold out 25% of liked ratings (>=4) into test set
    full_ratings = np.zeros((n_users, n_items), dtype=float)
    for u in range(n_users):
        rated_items = rng.choice(n_items, size=10, replace=False)
        full_ratings[u, rated_items] = rng.choice([2.0, 3.0, 4.0, 5.0], size=10, p=[0.15, 0.25, 0.35, 0.25])

    train_ratings = full_ratings.copy()
    held_out_relevant = {}
    for u in range(n_users):
        liked_idx = np.where(full_ratings[u] >= 4.0)[0]
        if len(liked_idx) >= 2:
            hold_n = max(1, len(liked_idx) // 2)
            held = rng.choice(liked_idx, size=hold_n, replace=False)
            train_ratings[u, held] = 0.0  # Masked in train so candidate set includes held-out relevant items!
            held_out_relevant[u] = set(held.tolist())
        else:
            held_out_relevant[u] = set(liked_idx.tolist())

    svd = TruncatedSVD(n_components=8, random_state=seed)
    u_factors = svd.fit_transform(train_ratings)
    est_scores = np.dot(u_factors, svd.components_)

    precisions, recalls, ndcgs = [], [], []
    for u in range(n_users):
        rel_set = held_out_relevant[u]
        if not rel_set:
            continue
        # Recommend from items not already observed in train_ratings (includes held-out relevant items)
        candidate_items = [j for j in range(n_items) if train_ratings[u, j] == 0.0]
        ranked = sorted(candidate_items, key=lambda j: est_scores[u, j], reverse=True)[:k]
        hits = sum(1 for j in ranked if j in rel_set)
        prec = hits / float(k)
        rec = hits / float(len(rel_set))
        dcg = sum(1.0 / math.log2(idx + 2) for idx, j in enumerate(ranked) if j in rel_set)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(k, len(rel_set))))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        ndcgs.append(ndcg)

    user_index = {u: idx for idx, u in enumerate(users)}
    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "users": users,
            "user_index": user_index,
            "restaurants": restaurants,
            "svd": svd,
            "svd_scores": est_scores,
            "est_scores": est_scores,
        },
        "models/recommender.joblib",
    )

    metrics = {
        "evaluation_protocol": "held_out_liked_items_non_disjoint",
        "k": int(k),
        "users_evaluated": len(precisions),
        "precision_at_5": round(float(np.mean(precisions)), 4),
        "recall_at_5": round(float(np.mean(recalls)), 4),
        "ndcg_at_5": round(float(np.mean(ndcgs)), 4),
    }
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partC_recommender_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_recommender_evaluation(), indent=2))
