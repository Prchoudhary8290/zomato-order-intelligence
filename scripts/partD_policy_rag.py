import json
import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def run_policy_rag():
    with open("data/help_center.json", "r", encoding="utf-8") as f:
        hc_data = json.load(f)
    docs = hc_data["documents"] if isinstance(hc_data, dict) and "documents" in hc_data else hc_data

    with open("data/golden_set.json", "r", encoding="utf-8") as f:
        gs_data = json.load(f)
    questions = gs_data["questions"] if isinstance(gs_data, dict) and "questions" in gs_data else gs_data

    doc_ids = [str(d["doc_id"]) for d in docs]
    doc_texts = [str(d["text"]) for d in docs]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
    doc_matrix = vectorizer.fit_transform(doc_texts)

    top_k = 3
    hit_at_1 = 0
    hit_at_3 = 0
    citation_grounding_ok = 0

    for item in questions:
        q_text = str(item["question"])
        expected_doc = str(item["expected_doc_id"])

        q_vec = vectorizer.transform([q_text])
        sims = cosine_similarity(q_vec, doc_matrix).ravel()
        top_indices = np.argsort(sims)[::-1][:top_k]
        retrieved_ids = [doc_ids[i] for i in top_indices]

        if retrieved_ids[0] == expected_doc:
            hit_at_1 += 1
        if expected_doc in retrieved_ids:
            hit_at_3 += 1

        # Verify that the top retrieved passage shares lexical overlap with the question
        top_tokens = _tokenize(doc_texts[top_indices[0]])
        q_tokens = _tokenize(q_text) - {"the", "is", "a", "an", "for", "of", "to", "in", "on", "what", "when", "how", "does", "do"}
        if len(top_tokens & q_tokens) > 0:
            citation_grounding_ok += 1

    n_q = max(len(questions), 1)
    recall_at_1 = float(hit_at_1 / n_q)
    recall_at_3 = float(hit_at_3 / n_q)
    grounding_rate = float(citation_grounding_ok / n_q)

    # Edge-case / refusal check on out-of-policy / unsupported request
    edge_q = "Can Zomato issue a cryptocurrency refund or guarantee flight ticket reimbursement?"
    edge_sims = cosine_similarity(vectorizer.transform([edge_q]), doc_matrix).ravel()
    max_edge_sim = float(np.max(edge_sims))
    refusal_triggered = max_edge_sim < 0.25

    print(
        f"RAG_EVAL | QUESTIONS={len(questions)} | DOCS={len(docs)} "
        f"| RECALL@1={recall_at_1:.4f} | RECALL@3={recall_at_3:.4f} "
        f"| GROUNDING={grounding_rate:.4f} | EDGE_MAX_SIM={max_edge_sim:.4f} | EDGE_REFUSAL={refusal_triggered}",
        flush=True,
    )

    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    joblib.dump({
        "doc_ids": doc_ids,
        "doc_texts": doc_texts,
        "vectorizer": vectorizer,
        "doc_matrix": doc_matrix,
        "refusal_threshold": 0.25,
    }, "models/policy_rag_index.joblib")

    log_row = pd.DataFrame([{
        "stage": "D6_rag",
        "model": "tfidf_cosine_rag",
        "recall_at_1": round(recall_at_1, 4),
        "recall_at_3": round(recall_at_3, 4),
        "grounding_rate": round(grounding_rate, 4),
        "edge_max_sim": round(max_edge_sim, 4),
    }])
    log_path = "experiments/experiment_log.csv"
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_row], ignore_index=True)
    else:
        combined = log_row
    combined.to_csv(log_path, index=False)


if __name__ == "__main__":
    run_policy_rag()
