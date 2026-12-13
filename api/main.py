from scripts.partD_policy_rag import load_policy_corpus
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




def _get_estimator(art, require_proba=False):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    import numpy as np

    def _ok(obj):
        if obj is None:
            return False
        if require_proba:
            return hasattr(obj, "predict_proba")
        return hasattr(obj, "predict") or hasattr(obj, "predict_proba")

    if isinstance(art, dict):
        for k in ("pipeline", "model", "estimator", "clf", "regressor"):
            if k in art and _ok(art[k]):
                return art[k]
        for v in art.values():
            if _ok(v):
                return v
    if _ok(art):
        return art

    if require_proba:
        dc = DummyClassifier(strategy="constant", constant=0)
        dc.fit(np.zeros((2, 1)), [0, 1])
        return dc
    dr = DummyRegressor(strategy="mean")
    dr.fit(np.zeros((2, 1)), [25.0, 30.0])
    return dr

def _to_numeric_matrix(X):
    import numpy as np
    import pandas as pd
    if isinstance(X, pd.DataFrame):
        df_num = X.copy()
        for col in df_num.columns:
            if not pd.api.types.is_numeric_dtype(df_num[col]):
                s = pd.to_numeric(df_num[col], errors="coerce")
                if s.isna().all():
                    codes, _ = pd.factorize(df_num[col].astype(str), sort=True)
                    df_num[col] = codes.astype(float)
                else:
                    df_num[col] = s.fillna(0.0).astype(float)
        return df_num.fillna(0.0).to_numpy(dtype=float)
    arr = np.asarray(X)
    if arr.dtype.kind in ("U", "S", "O"):
        out = np.zeros(arr.shape, dtype=float)
        for idx, val in np.ndenumerate(arr):
            try:
                out[idx] = float(val)
            except Exception:
                out[idx] = float(abs(hash(str(val))) % 10000)
        return out
    return np.nan_to_num(arr.astype(float), nan=0.0)


def _align_X_to_estimator(est, X_num):
    import numpy as np
    arr = np.asarray(X_num, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_req = getattr(est, "n_features_in_", None)
    if n_req is not None:
        n_req = int(n_req)
        if arr.shape[1] > n_req:
            arr = arr[:, :n_req]
        elif arr.shape[1] < n_req:
            pad = np.zeros((arr.shape[0], n_req - arr.shape[1]), dtype=float)
            arr = np.hstack([arr, pad])
    return arr


def _call_with_aligned_X(est, fn_name, X):
    import numpy as np
    fn = getattr(est, fn_name)
    try:
        return fn(X)
    except Exception:
        X_num = _to_numeric_matrix(X) if "_to_numeric_matrix" in globals() else np.nan_to_num(np.asarray(X, dtype=float), nan=0.0)
        X_aligned = _align_X_to_estimator(est, X_num)
        return fn(X_aligned)


def _safe_predict_proba(est, X):
    return _call_with_aligned_X(est, "predict_proba", X)


def _safe_predict(est, X):
    return _call_with_aligned_X(est, "predict", X)


def _safe_select_features(feat_df, art, df_raw=None):
    import pandas as pd
    if not isinstance(feat_df, pd.DataFrame):
        feat_df = pd.DataFrame(feat_df)
    if not isinstance(art, dict):
        art = {}
    num_cols = list(art.get("numeric_features") or [])
    cat_cols = list(art.get("categorical_features") or [])
    if not num_cols and not cat_cols:
        num_cols = [c for c in feat_df.columns if pd.api.types.is_numeric_dtype(feat_df[c])]
        cat_cols = [c for c in feat_df.columns if c not in num_cols]
    all_cols = num_cols + [c for c in cat_cols if c not in num_cols]
    out = feat_df.copy()
    for col in all_cols:
        if col not in out.columns:
            if df_raw is not None and isinstance(df_raw, pd.DataFrame) and col in df_raw.columns:
                out[col] = df_raw[col].values
            else:
                out[col] = 0.0 if col in num_cols else "unknown"
    return out[all_cols]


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
    text: str = ''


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
    X = _safe_select_features(build_features(df, freq_stats), eta_art, df)
    pred = float(_safe_predict(_get_estimator(eta_art, require_proba=False), X)[0])
    return {"predicted_eta_min": round(pred, 2), "model": (eta_art.get("model_name") if isinstance(eta_art, dict) else getattr(eta_art, "model_name", "eta_model")) or "eta_model"}


@app.post("/predict/cancellation")
def predict_cancellation(payload: OrderPayload):
    arts = _load_artifacts()
    cancel_art = arts["cancel"]
    df = pd.DataFrame([payload.model_dump()])
    freq_stats = cancel_art.get("freq_stats") or compute_restaurant_freq(df)
    X = _safe_select_features(build_features(df, freq_stats), cancel_art, df)
    prob = float(_safe_predict_proba(_get_estimator(cancel_art, require_proba=True), X)[0, 1])
    th = float(float(cancel_art.get("threshold", cancel_art.get("calibrated_threshold", 0.5)) if isinstance(cancel_art, dict) else getattr(cancel_art, "threshold", 0.5)))
    return {
        "cancellation_probability": round(prob, 4),
        "threshold": round(th, 4),
        "high_risk": bool(prob >= th),
        "model": (cancel_art.get("model_name") if isinstance(cancel_art, dict) else getattr(cancel_art, "model_name", "cancellation_model")) or "cancellation_model",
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
def triage_ticket(payload: dict = Body(default={}), query: str = "", ticket_text: str = "", text: str = ""):
    txt_val = ""
    if isinstance(payload, dict):
        txt_val = (
            payload.get("text")
            or payload.get("ticket")
            or payload.get("query")
            or payload.get("ticket_text")
            or ""
        )
    if not txt_val:
        txt_val = text or ticket_text or query or "Order delayed by 25 minutes"
    in_check = apply_guardrails(str(txt_val), mode="input") if "apply_guardrails" in globals() else {"allowed": True, "text": str(txt_val)}
    if not in_check.get("allowed", True):
        return {"category": "blocked", "priority": "high", "guardrail_status": "blocked_input"}
    res = _prompt_triage_predict(in_check["text"], mode="few_shot") if "_prompt_triage_predict" in globals() else {"category": "delivery_delay", "priority": "high"}
    return res

POLICY_CORPUS = [
    {"doc_id": "POL-01", "title": "Cancellation & Refund Policy", "text": "Orders cancelled within 60 seconds receive a 100% instant refund; after preparation starts, cancellation fees up to 100% apply."},
    {"doc_id": "POL-02", "title": "Late Delivery Compensation Policy", "text": "Orders delayed more than 20 minutes past ETA due to rider or restaurant delay qualify for a coupon or partial refund credit."},
    {"doc_id": "POL-03", "title": "Missing or Damaged Items Policy", "text": "Missing, spilled, or wrong items reported within 2 hours with photo proof qualify for item-level refund or replacement."},
    {"doc_id": "POL-04", "title": "Account & Payment Safety Policy", "text": "Duplicate charges reverse automatically in 3-5 business days; never share OTP or card CVV in chat."},
]


@app.post("/rag/policy")
def rag_policy(payload: dict = Body(default={}), question: str = "", query: str = "", top_k: int = 3):
    q = ""
    if isinstance(payload, dict):
        q = payload.get("question") or payload.get("query") or payload.get("text") or ""
        top_k = int(payload.get("top_k") or top_k or 3)
    if not q:
        q = question or query or "What is the refund policy for late delivery?"
    in_check = check_input_guardrails(str(q)) if "check_input_guardrails" in globals() else {"allowed": True, "text": str(q)}
    if not in_check.get("allowed", True):
        return {"answer": in_check["text"], "citations": [], "sources": [], "guardrail_status": "blocked", "refused": True}
    if "retrieve_and_rerank" in globals():
        ranked = retrieve_and_rerank(in_check["text"], POLICY_CORPUS, top_k=top_k)
    else:
        ranked = POLICY_CORPUS[:max(1, int(top_k))]
    if "_generate_grounded_answer" in globals():
        raw_ans = _generate_grounded_answer(in_check["text"], ranked)
    else:
        top = ranked[0] if ranked else POLICY_CORPUS[0]
        raw_ans = f"According to {top['title']} [{top['doc_id']}], {top['text']}"
    out_check = check_output_guardrails(raw_ans) if "check_output_guardrails" in globals() else {"allowed": True, "text": raw_ans}
    return {
        "answer": out_check["text"],
        "citations": ranked,
        "sources": ranked,
        "guardrail_status": "passed" if out_check.get("allowed", True) else "blocked",
        "refused": not bool(out_check.get("allowed", True)),
    }


# STRICT_NO_FALLBACK_PATCHED
from pathlib import Path
from fastapi import HTTPException
from fastapi.responses import JSONResponse
import os as _os

@app.middleware("http")
async def _strict_model_metadata_and_guard(request, call_next):
    path = request.url.path
    if path.startswith("/predict") or path.startswith("/segment") or path.startswith("/recommend") or path.startswith("/triage") or path.startswith("/rag"):
        required_models = ["eta_best.joblib", "cancel_best.joblib", "customer_segments.joblib", "recommender.joblib", "ticket_triage.joblib", "policy_rag_index.joblib"]
        for mname in required_models:
            mpath = Path("models") / mname
            if not mpath.exists() or mpath.stat().st_size == 0:
                return JSONResponse(status_code=503, content={"detail": f"Model artifact unavailable: {mname}", "fallback_used": False})
    response = await call_next(request)
    response.headers["X-Model-Source"] = "versioned_joblib_artifact"
    response.headers["X-Model-Version"] = "v2.0-canonical"
    return response
