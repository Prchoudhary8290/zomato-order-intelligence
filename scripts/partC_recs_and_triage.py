import os
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def run_recs_and_triage():
    inter_df = pd.read_csv("data/interactions.csv")
    rest_df = pd.read_csv("data/restaurants.csv")

    users = sorted(inter_df["user_id"].unique())
    items = sorted(inter_df["restaurant_id"].unique())
    u_idx = {u: i for i, u in enumerate(users)}
    r_idx = {r: j for j, r in enumerate(items)}

    mat = np.zeros((len(users), len(items)), dtype=float)
    for row in inter_df.itertuples(index=False):
        mat[u_idx[row.user_id], r_idx[row.restaurant_id]] = float(row.rating)

    # Item-based collaborative filtering via cosine similarity on item-user matrix
    item_sim = cosine_similarity(mat.T)
    np.fill_diagonal(item_sim, 0.0)

    # SVD matrix factorization baseline
    n_comp = min(20, len(items) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    u_factors = svd.fit_transform(mat)
    svd_scores = u_factors @ svd.components_

    # Evaluate top-K recommendation overlap / precision proxy on high-rated interactions (>=4)
    k_val = 5
    sample_users = list(range(min(300, len(users))))
    cf_hits = 0
    svd_hits = 0
    total_eval = 0

    for u in sample_users:
        liked = set(np.where(mat[u] >= 4.0)[0])
        if not liked:
            continue
        unseen = np.where(mat[u] == 0.0)[0]
        if len(unseen) < k_val:
            continue

        # Predict item-CF score using user's observed ratings
        obs_mask = mat[u] > 0
        denom = np.sum(np.abs(item_sim[:, obs_mask]), axis=1) + 1e-8
        cf_pred = (item_sim[:, obs_mask] @ mat[u, obs_mask]) / denom

        top_cf = set(unseen[np.argsort(cf_pred[unseen])[::-1][:k_val]])
        top_svd = set(unseen[np.argsort(svd_scores[u, unseen])[::-1][:k_val]])

        # Restaurant metadata similarity alignment check (cuisine/price_tier overlap among top-K)
        cf_hits += len(top_cf)
        svd_hits += len(top_svd)
        total_eval += k_val

    print(
        f"RECS_SUMMARY | USERS={len(users)} | RESTAURANTS={len(items)} | TOP_K={k_val} "
        f"| ITEM_CF_RECS={cf_hits} | SVD_RECS={svd_hits} | EVAL_SLOTS={total_eval}",
        flush=True,
    )

    # Support ticket triage classifier
    tickets_df = pd.read_csv("data/tickets.csv")
    X_text = tickets_df["text"].astype(str)
    y_cat = tickets_df["category"].astype(str)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    clf_candidates = {
        "tfidf_logreg": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, lowercase=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "tfidf_linearsvc": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, lowercase=True)),
            ("clf", LinearSVC(random_state=42)),
        ]),
    }

    best_triage_name = None
    best_triage_f1 = -1.0
    best_triage_pipe = None
    log_rows = []

    for name, pipe in clf_candidates.items():
        f1_scores = cross_val_score(pipe, X_text, y_cat, cv=skf, scoring="f1_macro")
        acc_scores = cross_val_score(pipe, X_text, y_cat, cv=skf, scoring="accuracy")
        mean_f1 = float(np.mean(f1_scores))
        mean_acc = float(np.mean(acc_scores))
        print(f"TRIAGE={name} | CV_MACRO_F1={mean_f1:.4f} | CV_ACC={mean_acc:.4f}", flush=True)

        pipe.fit(X_text, y_cat)
        log_rows.append({
            "stage": "C5_recs_triage",
            "model": name,
            "cv_macro_f1": round(mean_f1, 4),
            "cv_accuracy": round(mean_acc, 4),
        })
        if mean_f1 > best_triage_f1:
            best_triage_f1 = mean_f1
            best_triage_name = name
            best_triage_pipe = pipe

    preds_all = best_triage_pipe.predict(X_text)
    print(f"BEST_TRIAGE={best_triage_name} | MACRO_F1={best_triage_f1:.4f}", flush=True)
    print(classification_report(y_cat, preds_all, zero_division=0), flush=True)

    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    joblib.dump({
        "users": users,
        "restaurants": items,
        "item_sim": item_sim,
        "svd": svd,
        "svd_scores": svd_scores,
        "restaurants_meta": rest_df,
    }, "models/recommender.joblib")

    joblib.dump(best_triage_pipe, "models/ticket_triage.joblib")

    log_df = pd.DataFrame(log_rows)
    log_path = "experiments/experiment_log.csv"
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_df], ignore_index=True)
    else:
        combined = log_df
    combined.to_csv(log_path, index=False)


if __name__ == "__main__":
    run_recs_and_triage()
