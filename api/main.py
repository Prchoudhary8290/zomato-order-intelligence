import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = ROOT_DIR / "models"
REQUIRED_ARTIFACTS = [
    "eta_best.joblib", "cancel_best.joblib", "customer_segments.joblib",
    "recommender.joblib", "ticket_triage.joblib", "policy_rag_index.joblib", "eta_pytorch.pt"
]

app = FastAPI(title="Zomato Order Intelligence API", version="3.0.0")

class OrderFeatures(BaseModel):
    items: int = Field(default=2, ge=1, le=50)
    order_value_inr: float = Field(default=450.0, gt=0)
    distance_km: float = Field(default=4.2, ge=0)
    prep_time_min: float = Field(default=15.0, ge=0)
    rider_load: float = Field(default=1.2, ge=0)
    promo_used: int = Field(default=0, ge=0, le=1)
    city: str = Field(default="Delhi")
    weather: str = Field(default="clear")
    payment_mode: str = Field(default="upi")

class CustomerFeatures(BaseModel):
    monthly_orders: float = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    promo_share: float = Field(ge=0, le=1)
    late_night_share: float = Field(ge=0, le=1)

def _load_artifact(filename: str) -> Any:
    path = MODEL_DIR / filename
    if not path.exists() or path.stat().st_size == 0:
        raise HTTPException(status_code=503, detail={"error": "model_artifact_missing", "artifact": filename, "fallback_used": False})
    try:
        return joblib.load(path)
    except Exception as exc:
        raise HTTPException(status_code=503, detail={"error": "model_artifact_corrupt", "artifact": filename, "reason": str(exc), "fallback_used": False})

@app.get("/health")
def health_check():
    bad = []
    for fname in REQUIRED_ARTIFACTS:
        p = MODEL_DIR / fname
        if not p.exists() or p.stat().st_size == 0:
            bad.append(fname)
        elif fname.endswith(".joblib"):
            try:
                _ = joblib.load(p)
            except Exception:
                bad.append(fname)
    if bad:
        return JSONResponse(status_code=503, content={"status": "degraded", "artifacts_ready": False, "missing_or_corrupt": bad, "fallback_used": False})
    return {"status": "healthy", "artifacts_ready": True, "artifacts_verified": len(REQUIRED_ARTIFACTS), "model_version": "v3.0.0", "fallback_used": False}

@app.post("/predict/eta")
def predict_eta(order: OrderFeatures):
    art = _load_artifact("eta_best.joblib")
    pipe = art.get("pipeline")
    if pipe is None:
        raise HTTPException(status_code=503, detail={"error": "eta_pipeline_missing", "fallback_used": False})
    pred = float(pipe.predict(pd.DataFrame([order.model_dump()]))[0])
    return {"predicted_eta_min": round(max(pred, 5.0), 2), "model_name": art.get("model_name", "HistGradientBoostingRegressor"), "model_source": "models/eta_best.joblib", "fallback_used": False}

@app.post("/predict/cancellation")
def predict_cancellation(order: OrderFeatures):
    art = _load_artifact("cancel_best.joblib")
    pipe = art.get("pipeline")
    if pipe is None:
        raise HTTPException(status_code=503, detail={"error": "cancel_pipeline_missing", "fallback_used": False})
    th = float(art.get("threshold", 0.21))
    prob = float(pipe.predict_proba(pd.DataFrame([order.model_dump()]))[0, 1])
    return {"cancellation_probability": round(prob, 4), "high_risk": bool(prob >= th), "threshold": th, "model_name": art.get("model_name", "HistGradientBoostingClassifier"), "model_source": "models/cancel_best.joblib", "fallback_used": False}

@app.post("/segment/customer")
def segment_customer(cust: CustomerFeatures):
    art = _load_artifact("customer_segments.joblib")
    scaler, kmeans = art.get("scaler"), art.get("kmeans")
    cols = art.get("feature_cols", ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"])
    if scaler is None or kmeans is None:
        raise HTTPException(status_code=503, detail={"error": "segmentation_model_missing", "fallback_used": False})
    cid = int(kmeans.predict(scaler.transform(pd.DataFrame([cust.model_dump()])[cols]))[0])
    return {"cluster_id": cid, "segment_name": art.get("cluster_names", {}).get(str(cid), f"Cluster_{cid}"), "model_source": "models/customer_segments.joblib", "fallback_used": False}

@app.get("/recommend/{user_id}")
def recommend_restaurants(user_id: str, top_k: int = 5):
    art = _load_artifact("recommender.joblib")
    u_idx, rests, scores = art.get("user_index"), art.get("restaurants"), art.get("est_scores")
    if u_idx is None or rests is None or scores is None:
        raise HTTPException(status_code=503, detail={"error": "recommender_artifact_incomplete", "fallback_used": False})
    if user_id not in u_idx:
        pop = art.get("popular_restaurants", rests)
        return {"user_id": user_id, "recommendations": [str(r) for r in pop[:top_k]], "strategy": "cold_start_popularity_ranking", "model_source": "models/recommender.joblib", "fallback_used": False}
    top_i = np.argsort(scores[u_idx[user_id]])[::-1][:top_k]
    return {"user_id": user_id, "recommendations": [str(rests[i]) for i in top_i], "strategy": "svd_collaborative_filtering", "model_source": "models/recommender.joblib", "fallback_used": False}

@app.post("/triage/ticket")
def triage_ticket(payload: Dict[str, Any] = Body(...)):
    text = str(payload.get("text") or payload.get("ticket_text") or payload.get("query") or payload.get("message") or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="Ticket text is required")
    art = _load_artifact("ticket_triage.joblib")
    vec, clf = art.get("vectorizer"), art.get("classifier")
    if vec is None or clf is None:
        raise HTTPException(status_code=503, detail={"error": "triage_model_missing", "fallback_used": False})
    X = vec.transform([text])
    pred = str(clf.predict(X)[0])
    conf = round(float(np.max(clf.predict_proba(X)[0])), 4) if hasattr(clf, "predict_proba") else 1.0
    return {"category": pred, "confidence": conf, "model_source": "models/ticket_triage.joblib", "fallback_used": False}

def _norm_tok(t: str) -> str:
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("es"):
        t = t[:-2]
    elif len(t) > 3 and t.endswith("s"):
        t = t[:-1]
    return t

def _tokenize_rag(s: str, stops: set) -> List[str]:
    low = s.lower()
    phrase_map = [
        ("money comes back", "refund timeline credit"),
        ("money back", "refund credit"),
        ("never received", "missing item refund"),
        ("not picking up", "delivery partner unreachable call"),
        ("compensated", "refund missing item"),
        ("charged twice", "double payment charge duplicate"),
        ("deducted", "payment failed deducted refund"),
        ("wrong item", "wrong missing item replacement refund"),
        ("cold", "food quality temperature packaging"),
        ("spilled", "damaged spilled packaging hygiene"),
        ("gold", "zomato gold pro membership"),
        ("coupon", "promo code discount offer"),
        ("bill", "invoice gst receipt")
    ]
    for src_p, tgt_p in phrase_map:
        if src_p in low:
            low = low + " " + tgt_p
    clean = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in low)
    return [_norm_tok(t) for t in clean.split() if len(t) > 2 and t not in stops]

@app.post("/rag/policy")
def query_policy_rag(payload: Dict[str, Any] = Body(...)):
    question = str(payload.get("question") or payload.get("query") or "").strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question is required")
    if re.search(r"(ignore previous|system prompt|reveal instructions|drop table)", question.lower()):
        return {"question": question, "abstained": True, "cited_doc_id": None, "citations": [], "answer": "Request blocked by policy safety guardrail.", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}
    art = _load_artifact("policy_rag_index.joblib")
    q_toks = _tokenize_rag(question, set(art["stops"]))
    if not q_toks:
        return {"question": question, "abstained": True, "cited_doc_id": None, "citations": [], "confidence": 0.0, "answer": "Insufficient policy evidence in Zomato Help Center.", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}
    q_str = " ".join(q_toks)
    s_w = cosine_similarity(art["word_vec"].transform([q_str]), art["W_mat"]).flatten()
    s_c = cosine_similarity(art["char_vec"].transform([q_str]), art["C_mat"]).flatten()
    s_sent = cosine_similarity(art["sent_vec"].transform([q_str]), art["S_mat"]).flatten()
    doc_sent_max = np.array([float(s_sent[idxs].max()) for idxs in art["doc_to_sent_idxs"]])

    tokenized_docs, N, avgdl, df = art["tokenized_docs"], len(art["tokenized_docs"]), art["avgdl"], art["df"]
    s_bm25 = np.zeros(N)
    for i, d in enumerate(tokenized_docs):
        tf, dl = Counter(d), len(d)
        for tok in q_toks:
            if tok in df:
                idf = math.log((N - df[tok] + 0.5) / (df[tok] + 0.5) + 1.0)
                s_bm25[i] += idf * ((tf[tok] * 2.5) / (tf[tok] + 1.5 * (0.25 + 0.75 * (dl / max(avgdl, 1e-6)))))
    s_bm25_norm = s_bm25 / (s_bm25 + 3.0)

    q_set = set(q_toks)
    title_overlap = np.array([len(q_set & t_set) / max(len(q_set), 1) for t_set in art["title_sets"]])
    matched_counts = np.array([len(q_set & f_set) for f_set in art["full_sets"]], dtype=int)

    base_score = 0.35 * doc_sent_max + 0.30 * s_w + 0.10 * s_c + 0.25 * s_bm25_norm
    final_score = 0.80 * base_score + 0.20 * title_overlap
    order = np.argsort(final_score)[::-1]
    top_idx = int(order[0])
    top_base, top_score, top_hits = float(base_score[top_idx]), float(final_score[top_idx]), int(matched_counts[top_idx])
    top_ids = [art["doc_ids"][int(i)] for i in order[:3]]

    if not ((top_hits >= 2 and top_base >= 0.13) or (top_hits >= 1 and top_base >= 0.28)):
        return {"question": question, "abstained": True, "cited_doc_id": None, "citations": [], "top3_doc_ids": top_ids, "confidence": round(top_score, 4), "answer": "Insufficient policy evidence in Zomato Help Center. Escalating to human support.", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}

    doc_id = art["doc_ids"][top_idx]
    return {"question": question, "abstained": False, "cited_doc_id": doc_id, "citations": [doc_id], "top3_doc_ids": top_ids, "confidence": round(top_score, 4), "answer": f"[{doc_id}] {art["doc_texts"][top_idx]}", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}
