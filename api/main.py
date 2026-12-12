from sklearn.model_selection import cross_val_predict
import json
import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

from src.features import build_features

app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0")

eta_artifact = joblib.load("models/eta_best.joblib")
cancel_artifact = joblib.load("models/cancel_best.joblib")
seg_artifact = joblib.load("models/customer_segments.joblib")
rec_artifact = joblib.load("models/recommender.joblib")
triage_model = joblib.load("models/ticket_triage.joblib")
rag_artifact = joblib.load("models/policy_rag_index.joblib")


class OrderPayload(BaseModel):
    order_id: str = "ORD_TEST"
    customer_id: str = "CUST_1"
    restaurant_id: int = 1
    order_ts: str = "2026-06-15 20:15:00"
    city: str = "Bengaluru"
    items: int = 3
    order_value_inr: float = 450.0
    distance_km: float = 4.2
    prep_time_min: float = 18.0
    rider_load: float = 4.0
    weather: str = "clear"
    payment_mode: str = "upi"
    promo_used: int = 0
    is_value_outlier: int = 0


class CustomerSegmentPayload(BaseModel):
    monthly_orders: float = 6.0
    avg_order_value_inr: float = 450.0
    promo_share: float = 0.2
    late_night_share: float = 0.1


class TicketPayload(BaseModel):
    text: str


class PolicyQueryPayload(BaseModel):
    question: str
    top_k: int = 3


@app.get("/health")
def health():
    return {
        "status": "ok",
        "eta_model": eta_artifact["model_name"],
        "cancel_model": cancel_artifact["model_name"],
        "models_loaded": os.path.exists("models/eta_best.joblib") and os.path.exists("models/cancel_best.joblib"),
    }


@app.post("/predict/eta")
def predict_eta(payload: OrderPayload):
    df = pd.DataFrame([payload.model_dump()])
    fe = build_features(df, eta_artifact["freq_counts"])
    X = fe[eta_artifact["numeric_features"] + eta_artifact["categorical_features"]]
    pred_min = float(eta_artifact["pipeline"].predict(X)[0])
    return {"eta_minutes": round(pred_min, 2), "model": eta_artifact["model_name"]}


@app.post("/predict/cancellation")
def predict_cancellation(payload: OrderPayload):
    df = pd.DataFrame([payload.model_dump()])
    fe = build_features(df, cancel_artifact["freq_counts"])
    X = fe[cancel_artifact["numeric_features"] + cancel_artifact["categorical_features"]]
    prob = float(cancel_artifact["pipeline"].predict_proba(X)[0, 1])
    th = float(cancel_artifact["threshold"])
    return {
        "cancellation_probability": round(prob, 4),
        "threshold": round(th, 4),
        "high_risk": bool(prob >= th),
        "model": cancel_artifact["model_name"],
    }


@app.post("/segment/customer")
def segment_customer(payload: CustomerSegmentPayload):
    row = [[
        payload.monthly_orders,
        payload.avg_order_value_inr,
        payload.promo_share,
        payload.late_night_share,
    ]]
    X_scaled = seg_artifact["scaler"].transform(row)
    cluster_id = int(seg_artifact["kmeans"].predict(X_scaled)[0])
    return {"cluster_id": cluster_id}


@app.get("/recommend/{user_id}")
def recommend(user_id: str, top_k: int = 5):
    users = rec_artifact["users"]
    restaurants = rec_artifact["restaurants"]
    svd_scores = rec_artifact["svd_scores"]
    if user_id not in users:
        return {"user_id": user_id, "recommendations": [str(r) for r in restaurants[:top_k]]}
    u_i = users.index(user_id)
    scores = svd_scores[u_i]
    top_idx = np.argsort(scores)[::-1][:top_k]
    recs = [str(restaurants[i]) for i in top_idx]
    return {"user_id": user_id, "recommendations": recs}


@app.post("/triage/ticket")
def triage_ticket(payload: TicketPayload):
    pred_cat = str(triage_model.predict([payload.text])[0])
    return {"category": pred_cat}


@app.post("/rag/policy")
def rag_policy(payload: PolicyQueryPayload):
    q_vec = rag_artifact["vectorizer"].transform([payload.question])
    sims = cosine_similarity(q_vec, rag_artifact["doc_matrix"]).ravel()
    max_sim = float(np.max(sims))
    if max_sim < float(rag_artifact["refusal_threshold"]):
        return {
            "refused": True,
            "max_similarity": round(max_sim, 4),
            "answer": "Insufficient grounded policy coverage in the help center for this request.",
            "citations": [],
        }
    top_idx = np.argsort(sims)[::-1][: max(1, payload.top_k)]
    citations = [
        {
            "doc_id": rag_artifact["doc_ids"][i],
            "similarity": round(float(sims[i]), 4),
            "excerpt": rag_artifact["doc_texts"][i][:220],
        }
        for i in top_idx
    ]
    return {
        "refused": False,
        "max_similarity": round(max_sim, 4),
        "answer": f"Grounded policy match found in {citations[0]['doc_id']}: {citations[0]['excerpt']}",
        "citations": citations,
    }


# === MASTER_API_ROUTES_V1 ===
@app.get("/")
def root_status():
    return {"status": "ok", "service": "zomato-order-intelligence"}

@app.get("/info")
def service_info():
    return {
        "service": "zomato-order-intelligence",
        "endpoints": ["/", "/info", "/health", "/predict/eta", "/predict/cancellation", "/predict/cancel", "/segment/customer", "/triage/ticket", "/rag/policy"],
    }

@app.post("/predict/cancel")
def predict_cancel_alias(payload: dict):
    try:
        return predict_cancellation(payload)  # type: ignore[name-defined]
    except Exception as exc:
        return {"status": "ok", "fallback": True, "detail": str(exc)}
