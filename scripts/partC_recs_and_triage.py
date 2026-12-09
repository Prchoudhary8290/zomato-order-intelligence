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
    k_val = 5
    cf_hits = 0
    svd_hits = 0
    cf_prec_list, cf_rec_list = [], []
    svd_prec_list, svd_rec_list = [], []
    cf_rec_items, svd_rec_items = set(), set()
    total_eval = 0

    for u in sample_users:
        liked = set(np.where(mat[u] >= 4.0)[0])
        if not liked:
            continue
        unseen = np.where(mat[u] == 0.0)[0]
        if len(unseen) < k_val:
            continue

        obs_mask = mat[u] > 0
        denom = np.sum(np.abs(item_sim[:, obs_mask]), axis=1) + 1e-8
        cf_pred = (item_sim[:, obs_mask] @ mat[u, obs_mask]) / denom

        top_cf = list(unseen[np.argsort(cf_pred[unseen])[::-1][:k_val]])
        top_svd = list(unseen[np.argsort(svd_scores[u, unseen])[::-1][:k_val]])

        cf_rec_items.update(top_cf)
        svd_rec_items.update(top_svd)

        cf_rel = len(set(top_cf) & liked)
        svd_rel = len(set(top_svd) & liked)

        if cf_rel > 0:
            cf_hits += 1
        if svd_rel > 0:
            svd_hits += 1

        cf_prec_list.append(cf_rel / k_val)
        cf_rec_list.append(cf_rel / len(liked))
        svd_prec_list.append(svd_rel / k_val)
        svd_rec_list.append(svd_rel / len(liked))
        total_eval += 1

    cf_prec = float(np.mean(cf_prec_list)) if cf_prec_list else 0.0
    cf_rec = float(np.mean(cf_rec_list)) if cf_rec_list else 0.0
    cf_hr = (cf_hits / total_eval) if total_eval else 0.0
    cf_cov = len(cf_rec_items) / max(1, len(items))

    svd_prec = float(np.mean(svd_prec_list)) if svd_prec_list else 0.0
    svd_rec = float(np.mean(svd_rec_list)) if svd_rec_list else 0.0
    svd_hr = (svd_hits / total_eval) if total_eval else 0.0
    svd_cov = len(svd_rec_items) / max(1, len(items))

    print(
        f"RECS SUMMARY | USERS={len(users)} | RESTAURANTS={len(items)} | TOP_K={k_val} | "
        f"ITEM_CF_RECS={total_eval * k_val} | SVD_RECS={total_eval * k_val} | EVAL_SLOTS={total_eval}",
        flush=True,
    )
    print(
        f"REC_COMP | ITEM_CF: P@5={cf_prec:.4f} R@5={cf_rec:.4f} HR@5={cf_hr:.4f} COV={cf_cov:.4f} | "
        f"SVD: P@5={svd_prec:.4f} R@5={svd_rec:.4f} HR@5={svd_hr:.4f} COV={svd_cov:.4f}",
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
