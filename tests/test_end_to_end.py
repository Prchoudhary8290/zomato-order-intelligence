import shutil
from pathlib import Path
from fastapi.testclient import TestClient
from api.main import app
from mlops.release_gate import evaluate_release_gates

client = TestClient(app)

def test_release_gate_pass_and_negative_enforcement():
    res = evaluate_release_gates()
    assert res["passed"] is True, res
    # Verify gate blocks release when quality threshold is violated
    bad = evaluate_release_gates(min_roc_auc=0.99)
    assert bad["passed"] is False

def test_api_strict_no_fallback_on_missing_model():
    m_path = Path("models/eta_best.joblib")
    bak_path = Path("models/eta_best.joblib.bak")
    shutil.move(str(m_path), str(bak_path))
    try:
        resp = client.post("/predict/eta", json={"items": 2, "order_value_inr": 450, "distance_km": 4.2, "prep_time_min": 15, "rider_load": 1.2, "promo_used": 0, "city": "Delhi", "weather": "clear", "payment_mode": "upi"})
        assert resp.status_code == 503
        assert resp.json().get("fallback_used") is False
    finally:
        shutil.move(str(bak_path), str(m_path))

def test_all_endpoints_with_model_headers():
    payload = {"items": 2, "order_value_inr": 450, "distance_km": 4.2, "prep_time_min": 15, "rider_load": 1.2, "promo_used": 0, "city": "Delhi", "weather": "clear", "payment_mode": "upi"}
    r = client.post("/predict/eta", json=payload)
    assert r.status_code == 200
    assert r.headers.get("X-Model-Source") == "versioned_joblib_artifact"
    assert client.post("/predict/cancellation", json=payload).status_code == 200
    assert client.post("/segment/customer", json={"monthly_orders": 8, "avg_order_value_inr": 450, "promo_share": 0.3, "late_night_share": 0.1}).status_code == 200
    assert client.get("/recommend/1").status_code == 200
    assert client.post("/triage/ticket", json={"text": "Order delayed, need refund"}).status_code == 200
    assert client.post("/rag/policy", json={"question": "How long until my cancelled order money comes back?"}).status_code == 200
