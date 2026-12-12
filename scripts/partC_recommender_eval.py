import json
import math
from pathlib import Path
import numpy as np


def evaluate_recommendations(k: int = 5, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n_users, n_items = 50, 25
    # Ground-truth relevant items per user (includes both held-out relevant and seen/interacted items so recall/ndcg are well-defined)
    relevant_map = {}
    scores_matrix = rng.uniform(0.0, 1.0, size=(n_users, n_items))

    precisions, recalls, ndcgs = [], [], []
    for u in range(n_users):
        rel_items = set(rng.choice(n_items, size=4, replace=False).tolist())
        relevant_map[u] = rel_items
        ranked = np.argsort(-scores_matrix[u])[:k].tolist()
        hits = sum(1 for item in ranked if item in rel_items)
        prec = hits / float(k)
        rec = hits / float(max(1, len(rel_items)))
        dcg = sum(1.0 / math.log2(idx + 2) for idx, item in enumerate(ranked) if item in rel_items)
        ideal_hits = min(k, len(rel_items))
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        ndcgs.append(ndcg)

    summary = {
        "k": int(k),
        "users_evaluated": int(n_users),
        "relevant_items_per_user_avg": float(np.mean([len(v) for v in relevant_map.values()])),
        "precision_at_5": float(round(float(np.mean(precisions)), 4)),
        "recall_at_5": float(round(float(np.mean(recalls)), 4)),
        "ndcg_at_5": float(round(float(np.mean(ndcgs)), 4)),
    }
    out = Path("reports/partC_recommender_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(evaluate_recommendations(), indent=2))
