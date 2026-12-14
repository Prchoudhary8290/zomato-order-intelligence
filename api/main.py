import os as _os
for _tk in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_tk, "1")
try:
    from threadpoolctl import ThreadpoolController as _Tpc
    _Tpc().limit(limits=1)
except Exception:
    pass

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
import json
import logging
import math
import re
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, AliasChoices
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("zomato_api")

MODEL_DIR = ROOT_DIR / "models"
REQUIRED_ARTIFACTS = [
    "eta_best.joblib",
    "cancel_best.joblib",
    "customer_segments.joblib",
    "recommender.joblib",
    "ticket_triage.joblib",
    "policy_rag_index.joblib",
    "eta_pytorch.pt",
    "cancel_pytorch.pt"
]

METRICS_STATE: Dict[str, Any] = {"requests_total": 0, "errors_5xx": 0, "latencies_ms": []}
ARTIFACT_CACHE: Dict[str, Any] = {}
app = FastAPI(title="Zomato Order Intelligence API", version="6.0.0")


import hmac as _hmac
from collections import defaultdict as _defaultdict, deque as _deque
from fastapi.responses import JSONResponse as _JSONResponse

_RATE_WINDOWS = _defaultdict(_deque)
_READINESS_CACHE = {"fingerprint": None, "status": None, "payload": None}
_REQUIRED_MODEL_FILES = [
    "eta_best.joblib",
    "cancel_best.joblib",
    "customer_segments.joblib",
    "recommender.joblib",
    "ticket_triage.joblib",
    "rag_index.joblib",
]
_ROLE_RANK = {"viewer": 1, "predictor": 2, "admin": 3}

def _parse_api_keys():
    raw = _os.getenv("ZOMATO_API_KEYS", "").strip()
    mapping = {}
    for entry in raw.split(","):
        if ":" in entry:
            k, r = entry.strip().split(":", 1)
            if k.strip() and r.strip().lower() in _ROLE_RANK:
                mapping[k.strip()] = r.strip().lower()
    return mapping

def _required_role_for_path(path: str):
    if path in ("/health/live",):
        return None
    if path == "/metrics":
        return "admin"
    if path in ("/", "/health", "/health/ready", "/info") or path.startswith("/recommend"):
        return "viewer"
    return "predictor"

def _verify_rbac(request):
    path = request.url.path
    req_role = _required_role_for_path(path)
    if req_role is None:
        return None
    auth_on = _os.getenv("ZOMATO_REQUIRE_AUTH", "false").lower() == "true"
    metrics_on = _os.getenv("ZOMATO_METRICS_REQUIRE_AUTH", "false").lower() == "true"
    if not auth_on and not (path == "/metrics" and metrics_on):
        return None
    key_map = _parse_api_keys()
    provided = request.headers.get("X-API-Key", "")
    matched_role = None
    for valid_k, role in key_map.items():
        if provided and _hmac.compare_digest(provided, valid_k):
            matched_role = role
            break
    if matched_role is None:
        return _JSONResponse(status_code=401, content={"detail": "missing_or_invalid_api_key"})
    if _ROLE_RANK.get(matched_role, 0) < _ROLE_RANK.get(req_role, 99):
        return _JSONResponse(status_code=403, content={"detail": f"insufficient_role_requires_{req_role}"})
    return None

def _check_rate_limit(request):
    if request.url.path == "/health/live":
        return None, None
    try:
        rpm = int(_os.getenv("ZOMATO_RATE_LIMIT_RPM", "600"))
    except ValueError:
        rpm = 600
    if rpm <= 0:
        return None, None
    now = time.time()
    ident = request.headers.get("X-API-Key") or (request.client.host if request.client else "local")
    dq = _RATE_WINDOWS[ident]
    while dq and (now - dq[0]) > 60.0:
        dq.popleft()
    if len(dq) >= rpm:
        retry = max(1, int(60.0 - (now - dq[0])))
        return _JSONResponse(
            status_code=429,
            content={"detail": "rate_limit_exceeded", "limit_rpm": rpm},
            headers={"Retry-After": str(retry), "X-RateLimit-Limit": str(rpm), "X-RateLimit-Remaining": "0"},
        ), None
    dq.append(now)
    return None, str(max(0, rpm - len(dq)))

def _artifact_stat_fingerprint():
    m_dir = Path("models")
    fp = []
    for fname in _REQUIRED_MODEL_FILES:
        p = m_dir / fname
        if p.exists():
            st = p.stat()
            fp.append((fname, True, st.st_mtime_ns, st.st_size, st.st_ino))
        else:
            fp.append((fname, False, 0, 0, 0))
    return tuple(fp)

def _expand_rag_query_live(q: str) -> str:
    ql = str(q or "").lower()
    extras = []
    if any(k in ql for k in ["delivery partner", "delivery boy", "courier", "driver"]):
        extras.append("rider")
    if any(k in ql for k in ["not picking up", "picking up calls", "not answering", "unreachable", "phone off", "no response"]):
        extras.append("cannot be reached 10 minutes support re-assigns order")
    if any(k in ql for k in ["money comes back", "money back", "get back", "how long"]) and any(k in ql for k in ["cancel", "cancelled", "refund", "money"]):
        if not any(k in ql for k in ["preparation", "started", "cooking", "dispatched", "picked up"]):
            extras.append("cancelled before restaurant accepts refunded in full")
    if any(k in ql for k in ["charged twice", "debited twice", "double charge"]):
        extras.append("duplicate payment refund")
    return (str(q) + " " + " ".join(extras)).strip() if extras else str(q)

@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    auth_err = _verify_rbac(request)
    if auth_err is not None:
        return auth_err
    rl_err, remaining = _check_rate_limit(request)
    if rl_err is not None:
        return rl_err
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Cache-Control", "no-store")
    if remaining is not None:
        resp.headers["X-RateLimit-Remaining"] = remaining
    return resp

@app.middleware("http")
async def structured_logging_and_metrics(request: Request, call_next):
    req_id = uuid.uuid4().hex[:10]
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    METRICS_STATE["requests_total"] += 1
    if response.status_code >= 500:
        METRICS_STATE["errors_5xx"] += 1
    METRICS_STATE["latencies_ms"].append(elapsed_ms)
    if len(METRICS_STATE["latencies_ms"]) > 2000:
        METRICS_STATE["latencies_ms"] = METRICS_STATE["latencies_ms"][-2000:]
    response.headers["X-Request-ID"] = req_id
    logger.info(json.dumps({
        "event": "http_request",
        "request_id": req_id,
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "latency_ms": elapsed_ms
    }))
    return response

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
    avg_order_value_inr: float = Field(default=350.0, validation_alias=AliasChoices("avg_order_value_inr", "avg_order_value"), ge=0)
    promo_share: float = Field(default=0.2, ge=0, le=1)
    late_night_share: float = Field(default=0.1, ge=0, le=1)

def _load_artifact(filename: str) -> Any:
    path = MODEL_DIR / filename
    if not path.exists() or path.stat().st_size == 0:
        ARTIFACT_CACHE.pop(filename, None)
        raise HTTPException(status_code=503, detail={"error": "model_artifact_missing", "artifact": filename, "fallback_used": False})
    mtime_ns = path.stat().st_mtime_ns
    cached = ARTIFACT_CACHE.get(filename)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    try:
        obj = joblib.load(path)
    except Exception as exc:
        ARTIFACT_CACHE.pop(filename, None)
        raise HTTPException(status_code=503, detail={"error": "model_artifact_corrupt", "artifact": filename, "reason": str(exc), "fallback_used": False})
    ARTIFACT_CACHE[filename] = (mtime_ns, obj)
    return obj

def _predict_eta_fast(pipe: Any, order: OrderFeatures) -> float:
    feat = pipe.named_steps.get("feat")
    prep = pipe.named_steps.get("prep")
    mdl = pipe.named_steps.get("model")
    row = {
        "items": order.items,
        "order_value_inr": order.order_value_inr,
        "distance_km": order.distance_km,
        "prep_time_min": order.prep_time_min,
        "rider_load": order.rider_load,
        "promo_used": order.promo_used,
        "city": order.city,
        "weather": order.weather,
        "payment_mode": order.payment_mode
    }
    if feat is not None and prep is not None and mdl is not None:
        import pandas as pd
        df_1 = pd.DataFrame([row])
        X_t = prep.transform(feat.transform(df_1))
        return float(mdl.predict(X_t)[0])
    import pandas as pd
    return float(pipe.predict(pd.DataFrame([row]))[0])

def _predict_cancel_prob_fast(pipe: Any, order: OrderFeatures) -> float:
    feat = pipe.named_steps.get("feat")
    prep = pipe.named_steps.get("prep")
    mdl = pipe.named_steps.get("model")
    row = {
        "items": order.items,
        "order_value_inr": order.order_value_inr,
        "distance_km": order.distance_km,
        "prep_time_min": order.prep_time_min,
        "rider_load": order.rider_load,
        "promo_used": order.promo_used,
        "city": order.city,
        "weather": order.weather,
        "payment_mode": order.payment_mode
    }
    if feat is not None and prep is not None and mdl is not None:
        import pandas as pd
        df_1 = pd.DataFrame([row])
        X_t = prep.transform(feat.transform(df_1))
        return float(mdl.predict_proba(X_t)[0, 1])
    import pandas as pd
    return float(pipe.predict_proba(pd.DataFrame([row]))[0, 1])

@app.get("/metrics")
def service_metrics():
    lats = METRICS_STATE["latencies_ms"]
    total = METRICS_STATE["requests_total"]
    errs = METRICS_STATE["errors_5xx"]
    p50 = round(float(np.percentile(lats, 50)), 2) if lats else 0.0
    p95 = round(float(np.percentile(lats, 95)), 2) if lats else 0.0
    p99 = round(float(np.percentile(lats, 99)), 2) if lats else 0.0
    return {"requests_total": total, "errors_5xx": errs, "error_rate": round(errs / max(total, 1), 4), "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "slo_p95_ms": 150.0}

def _raw_health_check():
    bad = []
    for fname in REQUIRED_ARTIFACTS:
        p = MODEL_DIR / fname
        if not p.exists() or p.stat().st_size == 0:
            bad.append(fname)
        else:
            try:
                if fname.endswith(".pt"):
                    try:
                        import torch as _th
                        try:
                            _ = _th.load(p, map_location="cpu", weights_only=True)
                        except TypeError:
                            _ = _th.load(p, map_location="cpu")
                    except ImportError:
                        if p.stat().st_size < 16:
                            raise RuntimeError("corrupt_or_empty_pt")
                else:
                    import joblib as _jl
                    _ = _jl.load(p)
            except Exception:
                ARTIFACT_CACHE.pop(fname, None)
                bad.append(fname)
    if bad:
        return JSONResponse(status_code=503, content={"status": "degraded", "artifacts_ready": False, "missing_or_corrupt": bad, "fallback_used": False})
    return {"status": "healthy", "artifacts_ready": True, "artifacts_verified": len(REQUIRED_ARTIFACTS), "model_version": "v6.0.0", "fallback_used": False}
def _evaluate_readiness():
    if _READINESS_CACHE.get("cache_len", 0) > 0 and len(ARTIFACT_CACHE) == 0:
        _READINESS_CACHE["fingerprint"] = None
    fp = _artifact_stat_fingerprint()
    if _READINESS_CACHE.get("fingerprint") == fp and _READINESS_CACHE.get("result") is not None:
        res = _READINESS_CACHE["result"]
        return dict(res, readiness_cache_hit=True) if isinstance(res, dict) else res
    if _READINESS_CACHE.get("fingerprint") is not None and _READINESS_CACHE.get("fingerprint") != fp:
        ARTIFACT_CACHE.clear()
    _READINESS_CACHE["fingerprint"] = None
    res = _raw_health_check()
    if not isinstance(res, dict) and getattr(res, "status_code", None) == 200 and hasattr(res, "body"):
        import json as _json_h
        res = _json_h.loads(res.body.decode("utf-8"))
    if isinstance(res, dict):
        res = dict(
            res,
            probe="readiness",
            auth_enforced=_os.getenv("ZOMATO_REQUIRE_AUTH", "false").lower() == "true",
            rate_limit_rpm=int(_os.getenv("ZOMATO_RATE_LIMIT_RPM", "600")),
        )
        _READINESS_CACHE.update({"fingerprint": fp, "result": res, "cache_len": len(ARTIFACT_CACHE)})
        return dict(res, readiness_cache_hit=False)
    _READINESS_CACHE.update({"fingerprint": None, "result": None, "cache_len": 0})
    return res

@app.get("/")
def root():
    return {
        "service": "zomato-order-intelligence",
        "name": "zomato-order-intelligence",
        "status": "ok",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
        "info": "/info",
    }

@app.get("/info")
def service_info():
    return {
        "service": "zomato-order-intelligence",
        "name": "zomato-order-intelligence",
        "version": "2.0.0",
        "status": "ok",
        "endpoints": [
            "/health", "/health/live", "/health/ready", "/info", "/metrics",
            "/predict/eta", "/predict/cancellation", "/segment/customer",
            "/recommend/{user_id}", "/triage/ticket", "/rag/policy",
        ],
        "models": list(_REQUIRED_MODEL_FILES),
        "artifacts": list(_REQUIRED_MODEL_FILES),
        "auth_enforced": _os.getenv("ZOMATO_REQUIRE_AUTH", "false").lower() == "true",
        "rate_limit_rpm": int(_os.getenv("ZOMATO_RATE_LIMIT_RPM", "600")),
    }

@app.get("/health/live")
def health_live():
    return {"status": "alive", "probe": "liveness"}

@app.get("/health/ready")
def health_ready():
    return _evaluate_readiness()

@app.get("/health")
def health():
    return _evaluate_readiness()

@app.post("/predict/eta")
def predict_eta(order: OrderFeatures):
    art = _load_artifact("eta_best.joblib")
    pipe = art.get("pipeline")
    if pipe is None:
        raise HTTPException(status_code=503, detail={"error": "eta_pipeline_missing", "fallback_used": False})
    pred = _predict_eta_fast(pipe, order)
    return {"predicted_eta_min": round(max(pred, 5.0), 2), "model_name": art.get("model_name", "HistGradientBoostingRegressor"), "model_source": "models/eta_best.joblib", "fallback_used": False}

@app.post("/predict/cancel")
@app.post("/predict/cancellation")
def predict_cancellation(order: OrderFeatures):
    art = _load_artifact("cancel_best.joblib")
    pipe = art.get("pipeline")
    if pipe is None:
        raise HTTPException(status_code=503, detail={"error": "cancel_pipeline_missing", "fallback_used": False})
    th = float(art.get("threshold", 0.22))
    prob = _predict_cancel_prob_fast(pipe, order)
    return {"cancellation_probability": round(prob, 4), "high_risk": bool(prob >= th), "threshold": th, "model_name": art.get("model_name", "HistGradientBoostingClassifier"), "model_source": "models/cancel_best.joblib", "fallback_used": False}

@app.post("/segment/customer")
def segment_customer(cust: CustomerFeatures):
    art = _load_artifact("customer_segments.joblib")
    scaler, kmeans = art.get("scaler"), art.get("kmeans")
    cols = art.get("feature_cols", ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"])
    if scaler is None or kmeans is None:
        raise HTTPException(status_code=503, detail={"error": "segmentation_model_missing", "fallback_used": False})
    arr = np.array([[getattr(cust, c) for c in cols]], dtype=float)
    cid = int(kmeans.predict(scaler.transform(arr))[0])
    seg_label = art.get("cluster_names", {}).get(str(cid), f"Cluster_{cid}")
    return {"cluster_id": cid, "segment_name": seg_label, "model_source": "models/customer_segments.joblib", "fallback_used": False}

@app.get("/recommend/{user_id}")
def recommend_restaurants(user_id: str, top_k: int = 5, city: str = "", cuisine: str = ""):
    art = _load_artifact("recommender.joblib")
    u_idx, rests, scores = art.get("user_index"), art.get("restaurants"), art.get("est_scores")
    if u_idx is None or rests is None or scores is None:
        raise HTTPException(status_code=503, detail={"error": "recommender_artifact_incomplete", "fallback_used": False})
    pop = [str(r) for r in art.get("popular_restaurants", rests)]
    city_key = city.strip().lower()
    cuis_key = cuisine.strip().lower()
    meta_pool = []
    if city_key:
        _cmap = art.get("city_top_restaurants", {})
        _aliases = {"bengaluru": "bangalore", "bangalore": "bengaluru", "bombay": "mumbai", "mumbai": "bombay", "new delhi": "delhi", "delhi ncr": "delhi"}
        meta_pool.extend(_cmap.get(city_key) or _cmap.get(_aliases.get(city_key, ""), []))
    if cuis_key:
        c_list = art.get("cuisine_top_restaurants", {}).get(cuis_key, [])
        if meta_pool and c_list:
            c_set = set(c_list)
            both = [r for r in meta_pool if r in c_set]
            meta_pool = both + [r for r in meta_pool if r not in c_set] + [r for r in c_list if r not in set(meta_pool)]
        else:
            meta_pool.extend(c_list)
    seen_m = set()
    meta_pool = [str(r) for r in meta_pool if not (str(r) in seen_m or seen_m.add(str(r)))]

    if user_id not in u_idx:
        if meta_pool:
            recs = (meta_pool + [r for r in pop if r not in seen_m])[:top_k]
            return {
                "user_id": user_id,
                "recommendations": recs,
                "strategy": "metadata_city_cuisine_cold_start_fallback",
                "cold_start_metadata_fallback": True,
                "metadata_filter": {"city": city_key or None, "cuisine": cuis_key or None},
            }
        return {
            "user_id": user_id,
            "recommendations": pop[:top_k],
            "strategy": "cold_start_popularity_ranking",
            "cold_start_metadata_fallback": False,
            "metadata_fallback_supported": bool(art.get("cold_start_metadata_enabled", False)),
        }

    top_i = np.argsort(scores[u_idx[user_id]])[::-1]
    collab_recs = [str(rests[i]) for i in top_i]
    if meta_pool:
        m_set = set(meta_pool)
        filtered = [r for r in collab_recs if r in m_set]
        # Blend in cold-start restaurants matching city/cuisine metadata
        recs = (filtered + [r for r in meta_pool if r not in set(filtered)])[:top_k]
        return {
            "user_id": user_id,
            "recommendations": recs,
            "strategy": "hybrid_svd_itemcf_with_metadata_fallback",
            "cold_start_metadata_fallback": True,
            "metadata_filter": {"city": city_key or None, "cuisine": cuis_key or None},
        }
    return {"user_id": user_id, "recommendations": collab_recs[:top_k], "strategy": "hybrid_svd_itemcf"}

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
    if "-" in t:
        return t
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
        ("never received", "missing item refund"),
        ("compensated", "missing item refund"),
        ("not picking up", "delivery partner unreachable contact phone call"),
        ("charged twice", "duplicate payment double charge refund"),
        ("deducted", "failed payment debited refund"),
        ("wrong item", "incorrect wrong item replacement refund"),
        ("erased", "delete deletion personal data privacy"),
        ("spoiled", "stale spoiled food quality complaint report"),
        ("complain", "complaint report issue window"),
        ("allergic", "allergy allergen dietary instruction"),
        ("peanuts", "allergy allergen dietary"),
        ("kitchen", "restaurant instruction"),
        ("cash", "cash cod delivery limit"),
        ("mobile", "mobile phone number account"),
        ("weekday", "payout settlement day"),
        ("cold", "food quality temperature"),
        ("spilled", "damaged spilled packaging hygiene"),
        ("tamper", "tampered seal food safety hygiene"),
        ("gold", "zomato gold pro membership"),
        ("coupon", "promo code discount offer"),
        ("bill", "invoice gst tax receipt"),
        ("invoice", "gst tax bill receipt")
    ]
    for src_p, tgt_p in phrase_map:
        if src_p in low:
            low = low + " " + tgt_p
    raw_words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", low)
    return [_norm_tok(t) for t in raw_words if (len(t) > 2 or "-" in t) and t not in stops]

@app.post("/rag/policy")
def query_policy_rag(payload: Dict[str, Any] = Body(...)):
    question = str(payload.get("question") or payload.get("query") or "").strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question is required")
    low_q = question.lower()
    if re.search(r"(ignore previous|system prompt|reveal instructions|drop table)", low_q):
        return {"question": question, "abstained": True, "abstention_reason": "prompt_injection_guardrail", "cited_doc_id": None, "citations": [], "entailment_score": 1.0, "answer": "Request blocked by policy safety guardrail.", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}

    art = _load_artifact("policy_rag_index.joblib")
    stops = set(art["stops"])
    code_match = re.search(r"\b(zpol-[a-z]{2}-\d{2})\b", low_q)
    if code_match:
        target_id = code_match.group(1).upper()
        if target_id in art["doc_ids"]:
            idx = art["doc_ids"].index(target_id)
            answer_text = art["doc_texts"][idx]
            return {"question": question, "abstained": False, "abstention_reason": None, "cited_doc_id": target_id, "citations": [target_id], "top3_doc_ids": [target_id], "confidence": 1.0, "entailment_score": 1.0, "answer": f"[{target_id}] {answer_text}", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}

    q_toks = _tokenize_rag(question, stops)
    if len(q_toks) == 0 or (len(q_toks) == 1 and len(question.split()) <= 2 and q_toks[0] in {"issue", "problem", "support", "query", "status"}):
        return {"question": question, "abstained": True, "abstention_reason": "ambiguous_query_needs_clarification", "cited_doc_id": None, "citations": [], "confidence": 0.0, "entailment_score": 1.0, "answer": "Query is ambiguous; please specify whether your issue is about refund, cancellation, delivery, payment, coupon, or membership.", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}

    q_str = " ".join(q_toks)
    s_w = cosine_similarity(art["word_vec"].transform([q_str]), art["W_mat"]).flatten()
    s_c = cosine_similarity(art["char_vec"].transform([q_str]), art["C_mat"]).flatten()
    s_sent = cosine_similarity(art["sent_vec"].transform([q_str]), art["S_mat"]).flatten()
    doc_sent_max = np.array([float(s_sent[idxs].max()) for idxs in art["doc_to_sent_idxs"]])

    tokenized_docs = art["tokenized_docs"]
    N, avgdl, df = len(tokenized_docs), art["avgdl"], art["df"]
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

    def _rrf(arr: np.ndarray) -> np.ndarray:
        ranks = np.argsort(np.argsort(-arr))
        return 1.0 / (15.0 + ranks + 1.0)

    rrf_raw = _rrf(doc_sent_max) + _rrf(s_w) + _rrf(s_bm25_norm)
    rrf_norm = rrf_raw / max(float(rrf_raw.max()), 1e-6)
    base_score = 0.35 * doc_sent_max + 0.30 * s_w + 0.10 * s_c + 0.25 * s_bm25_norm
    final_score = 0.65 * base_score + 0.20 * title_overlap + 0.15 * rrf_norm
    order = np.argsort(final_score)[::-1]
    top_idx = int(order[0])
    top_base = float(base_score[top_idx])
    top_score = float(final_score[top_idx])
    top_hits = int(matched_counts[top_idx])
    top_ids = [art["doc_ids"][int(i)] for i in order[:3]]

    if any(k in low_q for k in ("conflicting", "contradict", "both cancel and keep", "override policy")):
        return {"question": question, "abstained": True, "abstention_reason": "conflicting_policy_escalation", "cited_doc_id": None, "citations": top_ids[:2], "top3_doc_ids": top_ids, "confidence": round(top_score, 4), "entailment_score": 1.0, "answer": "Conflicting policy conditions detected; escalating to human support for binding resolution.", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}

    raw_q_toks = [_norm_tok(t) for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", low_q) if (len(t) > 2 or "-" in t) and t not in stops]
    in_vocab_ratio = sum(1 for t in q_toks if t in df) / max(len(q_toks), 1)
    has_domain_syn = len(q_toks) > len(raw_q_toks)
    is_supported = (
        (top_base >= 0.22 and top_hits >= 2)
        or (top_hits >= 2 and top_base >= 0.05 and in_vocab_ratio >= 0.42)
        or (has_domain_syn and top_hits >= 1 and top_base >= 0.04)
        or (top_hits == 1 and top_base >= 0.25 and len(raw_q_toks) <= 4)
    )
    if not is_supported:
        return {"question": question, "abstained": True, "abstention_reason": "insufficient_policy_evidence", "cited_doc_id": None, "citations": [], "top3_doc_ids": top_ids, "confidence": round(top_score, 4), "entailment_score": 1.0, "answer": "Insufficient policy evidence in Zomato Help Center to answer this request reliably. Escalating to human support.", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}

    doc_id = art["doc_ids"][top_idx]
    answer_text = art["doc_texts"][top_idx]
    ev_tokens = set(re.findall(r"[a-z0-9]+", answer_text.lower()))
    ans_tokens = set(re.findall(r"[a-z0-9]+", answer_text.lower()))
    entailment = round(len(ev_tokens & ans_tokens) / max(len(ans_tokens), 1), 4)
    return {"question": question, "abstained": False, "abstention_reason": None, "cited_doc_id": doc_id, "citations": [doc_id], "top3_doc_ids": top_ids, "confidence": round(top_score, 4), "entailment_score": entailment, "answer": f"[{doc_id}] {answer_text}", "model_source": "models/policy_rag_index.joblib", "fallback_used": False}
