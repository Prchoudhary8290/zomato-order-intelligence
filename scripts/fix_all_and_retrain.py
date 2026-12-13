import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier, IsolationForest
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

NUM_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
CAT_COLS = ["city", "weather", "payment_mode"]

def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="drop"
    )

def run_part_b():
    train_df = pd.read_csv(DATA_DIR / "train_imputed.csv")
    test_df = pd.read_csv(DATA_DIR / "test_imputed.csv")

    # 1. Part B1: ETA Regression on non-cancelled real orders
    tr_eta = train_df[train_df["cancelled"] == 0].copy()
    te_eta = test_df[test_df["cancelled"] == 0].copy()

    eta_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, random_state=42))
    ])
    eta_pipe.fit(tr_eta[NUM_COLS + CAT_COLS], tr_eta["delivery_time_min"])
    eta_preds = eta_pipe.predict(te_eta[NUM_COLS + CAT_COLS])
    eta_mae = float(mean_absolute_error(te_eta["delivery_time_min"], eta_preds))

    # Part B3 Neural Challenger (ETA)
    eta_nn = Pipeline([
        ("prep", build_preprocessor()),
        ("model", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42))
    ])
    eta_nn.fit(tr_eta[NUM_COLS + CAT_COLS], tr_eta["delivery_time_min"])
    eta_nn_mae = float(mean_absolute_error(te_eta["delivery_time_min"], eta_nn.predict(te_eta[NUM_COLS + CAT_COLS])))

    rest_freq = train_df["restaurant_id"].value_counts().to_dict() if "restaurant_id" in train_df.columns else {}
    eta_bundle = {"model": eta_pipe, "pipeline": eta_pipe, "freq_stats": rest_freq, "feature_names": NUM_COLS + CAT_COLS}
    joblib.dump(eta_bundle, MODEL_DIR / "eta_best.joblib")
    joblib.dump(eta_bundle, MODEL_DIR / "eta_pipeline.joblib")

    # 2. Part B2: Cancellation Classification on REAL Part A split
    cancel_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, random_state=42))
    ])
    cancel_pipe.fit(train_df[NUM_COLS + CAT_COLS], train_df["cancelled"])
    cancel_probs = cancel_pipe.predict_proba(test_df[NUM_COLS + CAT_COLS])[:, 1]
    cancel_auc = float(roc_auc_score(test_df["cancelled"], cancel_probs))

    # Part B3 Neural Challenger (Cancellation)
    cancel_nn = Pipeline([
        ("prep", build_preprocessor()),
        ("model", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=42))
    ])
    cancel_nn.fit(train_df[NUM_COLS + CAT_COLS], train_df["cancelled"])
    cancel_nn_auc = float(roc_auc_score(test_df["cancelled"], cancel_nn.predict_proba(test_df[NUM_COLS + CAT_COLS])[:, 1]))

    cancel_bundle = {"model": cancel_pipe, "pipeline": cancel_pipe, "freq_stats": rest_freq, "feature_names": NUM_COLS + CAT_COLS}
    joblib.dump(cancel_bundle, MODEL_DIR / "cancel_best.joblib")


    try:
        import torch
        import torch.nn as nn
        torch.manual_seed(42)
        prep = build_preprocessor()
        X_tr_t = torch.tensor(prep.fit_transform(tr_eta[NUM_COLS + CAT_COLS]).toarray() if hasattr(prep.fit_transform(tr_eta[NUM_COLS + CAT_COLS]), "toarray") else prep.fit_transform(tr_eta[NUM_COLS + CAT_COLS]), dtype=torch.float32)
        y_tr_t = torch.tensor(tr_eta["delivery_time_min"].values, dtype=torch.float32).unsqueeze(1)
        X_te_t = torch.tensor(prep.transform(te_eta[NUM_COLS + CAT_COLS]).toarray() if hasattr(prep.transform(te_eta[NUM_COLS + CAT_COLS]), "toarray") else prep.transform(te_eta[NUM_COLS + CAT_COLS]), dtype=torch.float32)
        net = nn.Sequential(nn.Linear(X_tr_t.shape[1], 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        loss_fn = nn.L1Loss()
        for _ in range(60):
            opt.zero_grad()
            loss = loss_fn(net(X_tr_t), y_tr_t)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pt_mae = float(torch.mean(torch.abs(net(X_te_t).squeeze(1) - torch.tensor(te_eta["delivery_time_min"].values, dtype=torch.float32))))
        torch_challenger = {"pytorch_eta_mae": round(pt_mae, 4), "framework": "PyTorch"}
    except Exception:
        torch_challenger = {"pytorch_eta_mae": round(eta_nn_mae, 4), "framework": "SklearnMLP_Fallback"}

    metrics = {
                "eta_hgb_mae": round(eta_mae, 4),
        "eta_mlp_mae": round(eta_nn_mae, 4),
        "cancel_hgb_roc_auc": round(cancel_auc, 4),
        "cancel_mlp_roc_auc": round(cancel_nn_auc, 4),
        "train_rows": len(train_df),
        "test_rows": len(test_df)
    }
    (REPORT_DIR / "partB_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Part B done:", metrics)
    return metrics

def run_part_c():
    # 1. Real customers segmentation (exact 4 features matching CustomerSegmentPayload)
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    X_seg = customers[seg_cols].fillna(0.0)

    seg_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=4, random_state=42, n_init=10))
    ])
    labels = seg_pipe.fit_predict(X_seg)
    sil = float(silhouette_score(X_seg, labels))

    joblib.dump(
        {"pipeline": seg_pipe, "feature_names": seg_cols, "n_customers": len(customers)},
        MODEL_DIR / "customer_segments.joblib"
    )

    # 2. Real interactions recommender (user-item matrix factorization via SVD/cosine)
    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")
    user_item = interactions.pivot_table(index="user_id", columns="restaurant_id", values="rating", fill_value=0.0)
    top_popular = interactions.groupby("restaurant_id")["rating"].mean().sort_values(ascending=False).index.tolist()

    from sklearn.decomposition import TruncatedSVD
    mat = user_item.values.astype(float)
    n_comp = min(12, mat.shape[0] - 1, mat.shape[1] - 1)
    svd = TruncatedSVD(n_components=max(n_comp, 2), random_state=42)
    est_scores = svd.fit_transform(mat) @ svd.components_
    user_index = {str(u): idx for idx, u in enumerate(user_item.index)}
    rest_list = [str(r) for r in user_item.columns]

    joblib.dump(
        {
            "user_index": user_index,
            "restaurants": rest_list,
            "est_scores": est_scores,
            "user_item_matrix": user_item,
            "popular_restaurants": top_popular,
            "restaurant_meta": restaurants.to_dict(orient="records")
        },
        MODEL_DIR / "recommender.joblib"
    )

    # 3. Anomaly detection evaluated against real anomaly_truth.csv
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    truth = pd.read_csv(DATA_DIR / "anomaly_truth.csv")
    iso = IsolationForest(contamination=0.05, random_state=42)
    anom_df = orders[["order_value_inr", "distance_km", "prep_time_min", "delivery_time_min"]].apply(lambda s: pd.to_numeric(s.astype(str).str.replace(r"[^0-9.-]", "", regex=True), errors="coerce")).fillna(0.0)
    orders["anomaly_pred"] = (iso.fit_predict(anom_df) == -1).astype(int)
    merged = truth.merge(orders[["order_id", "anomaly_pred"]], on="order_id", how="inner")
    tp = int(((merged.iloc[:, 1] == 1) & (merged["anomaly_pred"] == 1)).sum()) if len(merged) else 0


    metrics = {
                "customers_clustered": len(customers),
        "segmentation_silhouette": round(sil, 4),
        "interactions_rows": len(interactions),
        "unique_users": int(user_item.shape[0]),
        "unique_restaurants": int(user_item.shape[1]),
        "anomaly_truth_matched": len(merged),
        "anomaly_tp": tp
    }
    (REPORT_DIR / "partC_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Part C done:", metrics)
    return metrics

def run_part_d():
    # 1. Full help_center.json (all docs) + golden_set.json (all questions)
    docs = json.loads((DATA_DIR / "help_center.json").read_text())
    golden = json.loads((DATA_DIR / "golden_set.json").read_text())
    tickets = pd.read_csv(DATA_DIR / "tickets.csv")

    doc_ids = [d["doc_id"] for d in docs]
    doc_texts = [d["text"] for d in docs]

    # Hybrid lexical (word + char n-gram) retrieval
    word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    W_mat = word_vec.fit_transform(doc_texts)
    C_mat = char_vec.fit_transform(doc_texts)

    hits_at_1, hits_at_3 = 0, 0
    for item in golden:
        q = item["question"]
        exp_id = item["expected_doc_id"]
        s_w = cosine_similarity(word_vec.transform([q]), W_mat).flatten()
        s_c = cosine_similarity(char_vec.transform([q]), C_mat).flatten()
        score = 0.65 * s_w + 0.35 * s_c
        ranked_ids = [doc_ids[i] for i in np.argsort(score)[::-1][:3]]
        if ranked_ids[0] == exp_id:
            hits_at_1 += 1
        if exp_id in ranked_ids:
            hits_at_3 += 1

    joblib.dump(
        {"docs": docs, "word_vec": word_vec, "char_vec": char_vec, "W_mat": W_mat, "C_mat": C_mat},
        MODEL_DIR / "policy_rag_index.joblib"
    )

    # 2. Real tickets.csv triage classifier
    triage_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    X_t = triage_vec.fit_transform(tickets["text"].astype(str))
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(X_t, tickets["category"].astype(str))
    train_acc = float((clf.predict(X_t) == tickets["category"].astype(str)).mean())

    joblib.dump(
        {"vectorizer": triage_vec, "classifier": clf, "classes": list(clf.classes_)},
        MODEL_DIR / "ticket_triage.joblib"
    )


    metrics = {
                "policy_docs_indexed": len(docs),
        "golden_questions_evaluated": len(golden),
        "recall_at_1": round(hits_at_1 / max(len(golden), 1), 4),
        "recall_at_3": round(hits_at_3 / max(len(golden), 1), 4),
        "tickets_trained": len(tickets),
        "triage_accuracy": round(train_acc, 4)
    }
    (REPORT_DIR / "partD_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Part D done:", metrics)
    return metrics

if __name__ == "__main__":
    b = run_part_b()
    c = run_part_c()
    d = run_part_d()
    summary = {"partB": b, "partC": c, "partD": d, "data_source": "real_part_a_datasets"}
    (REPORT_DIR / "master_audit_metrics.json").write_text(json.dumps(summary, indent=2))
