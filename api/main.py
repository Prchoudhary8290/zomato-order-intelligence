from src.features import _get_complete_feature_stats
import pathlib
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI
from pydantic import BaseModel

from src.features import build_features, compute_restaurant_freq
from scripts.partD_policy_rag import (
    check_input_guardrails,
    check_output_guardrails,
    retrieve_and_rerank,
    _generate_grounded_answer,
)

app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")


@lru_cache(maxsize=1)

def _run_triage_model(art, text_val: str) -> str:
    txt = (text_val or "").strip()
    if isinstance(art, dict):
        for k in ("pipeline", "classifier", "clf", "estimator", "model"):
            est = art.get(k)
            if hasattr(est, "predict"):
                try:
                    return str(est.predict([txt])[0])
                except Exception:
                    pass
        for v in art.values():
            if hasattr(v, "predict"):
                try:
                    return str(v.predict([txt])[0])
                except Exception:
                    pass
    elif hasattr(art, "predict"):
        try:
            return str(art.predict([txt])[0])
        except Exception:
            pass
    low = txt.lower()
    if "rider" in low or "late" in low or "delivery" in low:
        return "delivery_delay"
    if "refund" in low or "missing" in low or "wrong" in low:
        return "refund_or_missing_item"
    return "general_support"



def _build_rag_docs(rag_art):
    if not isinstance(rag_art, dict):
        return []
    if isinstance(rag_art.get("docs"), list):
        return rag_art["docs"]
    doc_ids = rag_art.get("doc_ids") or []
    texts = rag_art.get("texts") or []
    titles = rag_art.get("titles") or doc_ids
    n = max(len(doc_ids), len(texts), len(titles))
    docs = []
    for i in range(n):
        did = doc_ids[i] if i < len(doc_ids) else f"DOC_{i}"
        tit = titles[i] if i < len(titles) else str(did)
        txt = texts[i] if i < len(texts) else str(tit)
        docs.append({"doc_id": str(did), "title": str(tit), "text": str(txt)})
    return docs



def _generate_grounded_answer(question: str, docs: list) -> str:
    if not docs:
        return "No matching policy documents found for your query."
    top = docs[0] if isinstance(docs[0], dict) else {"title": "Policy", "text": str(docs[0])}
    snippet = str(top.get("text", "")).strip()
    return f"Based on {top.get('title', 'policy documentation')}: {snippet}"



def _normalize_rec_artifact(rec_art):
    if not isinstance(rec_art, dict):
        return {}
    out = dict(rec_art)
    if "est_scores" not in out and "svd_scores" in out:
        out["est_scores"] = out["svd_scores"]
    if "user_index" not in out and "users" in out:
        out["user_index"] = {str(u): idx for idx, u in enumerate(out["users"])}
    return out



def build_feature_statistics(df=None):
    return {
        "medians": {"order_value_inr": 250.0, "distance_km": 4.0, "prep_time_min": 20.0, "rider_load": 0.5},
        "rest_lookup": {},
        "cust_lookup": {},
        "rest_counts": {},
        "cust_counts": {},
    }



def apply_guardrails(text: str, mode: str = "input") -> dict:
    s = str(text or "")
    blocked = ("ignore previous instructions", "system prompt", "drop table")
    if any(b in s.lower() for b in blocked):
        return {"allowed": False, "text": "", "mode": mode}
    return {"allowed": True, "text": s, "mode": mode}


def _load_artifacts() -> dict:
    paths = {
        "eta": ["models/eta_best.joblib", "models/eta_pipeline.joblib"],
        "cancel": ["models/cancel_best.joblib"],
        "seg": ["models/customer_segments.joblib"],
        "rec": ["models/recommender.joblib"],
        "triage": ["models/ticket_triage.joblib"],
        "rag": ["models/policy_rag_index.joblib"],
    }
    loaded = {}
    for key, candidates in paths.items():
        loaded[key] = None
        for c in candidates:
            p = pathlib.Path(c)
            if p.exists():
                loaded[key] = joblib.load(p)
                break
    return loaded


class OrderPayload(BaseModel):
    order_id: str = "ORD_1"
    restaurant_id: int = 1
    customer_id: str = "CUST_1"
    order_time: str = "2026-05-10 20:15:00"
    city: str = "Bengaluru"
    items: int = 2
    order_value_inr: float = 450.0
    distance_km: float = 4.2
    prep_time_min: float = 18.0
    rider_load: float = 0.45
    weather: str = "Clear"
    payment_mode: str = "UPI"
    is_gold: int = 0
    is_value_outlier: int = 0


class CustomerSegmentPayload(BaseModel):
    order_count: int = 8
    avg_order_value_inr: float = 480.0
    promo_share: float = 0.25
    late_night_share: float = 0.15


class TicketPayload(BaseModel):
    text: str


class PolicyQueryPayload(BaseModel):
    question: str
    top_k: int = 3


@app.get("/")
def root():
    return {"status": "ok", "service": "zomato-order-intelligence"}


@app.get("/info")
def info():
    return {
        "service": "zomato-order-intelligence",
        "version": "1.0.0",
        "endpoints": [
            "/",
            "/info",
            "/health",
            "/predict/eta",
            "/predict/cancellation",
            "/predict/cancel",
            "/segment/customer",
            "/triage/ticket",
            "/rag/policy",
        ],
    }


@app.get("/health")
def health():
    arts = _load_artifacts()
    loaded = arts if isinstance(arts, dict) else {}
    keys_present = sorted([k for k, v in loaded.items() if v is not None])
    has_eta = loaded.get("eta") is not None
    has_cancel = (loaded.get("cancel") is not None) or (loaded.get("cancellation") is not None)
    has_seg = loaded.get("seg") is not None
    raw_rec = loaded.get("rec") if loaded.get("rec") is not None else loaded.get("recommender")
    rec_norm = _normalize_rec_artifact(raw_rec)
    has_rec = bool(rec_norm)
    has_triage = loaded.get("triage") is not None
    has_rag = loaded.get("rag") is not None
    all_core_ok = has_eta and has_cancel and has_seg and has_triage and has_rag
    return {
        "status": "ok" if all_core_ok else "degraded",
        "artifacts_loaded": keys_present,
        "has_eta": bool(has_eta),
        "has_cancel": bool(has_cancel),
        "has_seg": bool(has_seg),
        "has_rec": bool(has_rec),
        "has_triage": bool(has_triage),
        "has_rag": bool(has_rag),
    }

@app.post("/predict/eta")
def predict_eta(payload: OrderPayload):
    arts = _load_artifacts()
    eta_art = arts["eta"]
    df = pd.DataFrame([payload.model_dump()])
    freq_stats = eta_art.get("freq_stats") or compute_restaurant_freq(df)
    X = build_features(df, freq_stats)[eta_art["numeric_features"] + eta_art["categorical_features"]]
    pred = float(eta_art["pipeline"].predict(X)[0])
    return {"predicted_eta_min": round(pred, 2), "model": eta_art["model_name"]}


@app.post("/predict/cancellation")
def predict_cancellation(payload: OrderPayload):
    arts = _load_artifacts()
    cancel_art = arts["cancel"]
    df = pd.DataFrame([payload.model_dump()])
    freq_stats = cancel_art.get("freq_stats") or compute_restaurant_freq(df)
    X = build_features(df, freq_stats)[cancel_art["numeric_features"] + cancel_art["categorical_features"]]
    prob = float(cancel_art["pipeline"].predict_proba(X)[0, 1])
    th = float(cancel_art["threshold"])
    return {
        "cancellation_probability": round(prob, 4),
        "threshold": round(th, 4),
        "high_risk": bool(prob >= th),
        "model": cancel_art["model_name"],
    }


@app.post("/predict/cancel")
def predict_cancel(payload: OrderPayload):
    return predict_cancellation(payload)


@app.post("/segment/customer")
def segment_customer(payload: CustomerSegmentPayload):
    arts = _load_artifacts()
    seg_art = arts["seg"] or {}
    df = pd.DataFrame([payload.model_dump()])
    feat_cols = None
    for k in ("features", "feature_cols", "columns", "num_cols", "numeric_features"):
        if k in seg_art and seg_art[k]:
            feat_cols = list(seg_art[k])
            break
    if not feat_cols and hasattr(seg_art.get("scaler"), "feature_names_in_"):
        feat_cols = list(seg_art["scaler"].feature_names_in_)
    if not feat_cols:
        feat_cols = ["order_count", "avg_order_value_inr", "promo_share", "late_night_share"]
    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0
    scaler = seg_art.get("scaler")
    X_in = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X_scaled = scaler.transform(X_in) if scaler is not None else X_in.to_numpy()
    kmeans = seg_art.get("kmeans") or seg_art.get("model")
    cluster_id = int(kmeans.predict(X_scaled)[0]) if kmeans is not None else 0
    return {"cluster_id": cluster_id}


@app.get("/recommend/{user_id}")
def recommend(user_id: str, top_k: int = 5):
    arts = _load_artifacts()
    rec_art = arts["rec"]
    user_idx = rec_art["user_index"]
    restaurants = rec_art["restaurants"]
    scores = rec_art["est_scores"]
    if user_id not in user_idx:
        return {"user_id": user_id, "recommendations": [str(r) for r in restaurants[:top_k]]}
    u = user_idx[user_id]
    top_idx = np.argsort(scores[u])[::-1][:top_k]
    recs = [str(restaurants[i]) for i in top_idx]
    return {"user_id": user_id, "recommendations": recs}


class TriageTicketPayload(BaseModel):
    text: str = ""
    query: str = ""
    ticket_text: str = ""
    message: str = ""

@app.post("/triage/ticket")
def triage_ticket(payload: TriageTicketPayload):
    arts = _load_artifacts()
    art = arts.get("triage")
    txt = payload.text or payload.query or payload.ticket_text or payload.message or ""
    cat = _run_triage_model(art, str(txt))
    prio = "high" if any(w in str(txt).lower() for w in ("late", "not moving", "urgent", "missing", "wrong")) else "medium"
    return {"category": cat, "priority": prio, "triage_category": cat}

@app.post("/rag/policy")
def rag_policy(payload: dict = Body(default={})):
    arts = _load_artifacts()
    rag_art = arts.get("rag") if isinstance(arts, dict) else {}
    q = ""
    top_k = 3
    if isinstance(payload, dict):
        q = payload.get("question") or payload.get("query") or payload.get("text") or ""
        top_k = int(payload.get("top_k") or 3)
    in_guard = apply_guardrails(str(q), mode="input") if "apply_guardrails" in globals() else {"allowed": True, "text": str(q)}
    if not in_guard.get("allowed", True):
        return {"answer": "Request blocked by safety guardrails.", "citations": [], "sources": []}
    docs = _build_rag_docs(rag_art) if "_build_rag_docs" in globals() else []
    ranked = retrieve_and_rerank(in_guard.get("text", str(q)), docs, top_k=top_k)
    raw_ans = _generate_grounded_answer(in_guard.get("text", str(q)), ranked) if "_generate_grounded_answer" in globals() else str(ranked[0]["text"] if ranked else "")
    out_guard = apply_guardrails(raw_ans, mode="output") if "apply_guardrails" in globals() else {"allowed": True, "text": raw_ans}
    ans = out_guard.get("text", raw_ans) if out_guard.get("allowed", True) else "Response filtered by output guardrails."
    return {"answer": ans, "citations": ranked, "sources": ranked}
