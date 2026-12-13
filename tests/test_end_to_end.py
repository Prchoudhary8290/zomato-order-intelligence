import shutil
from pathlib import Path
from fastapi.testclient import TestClient
from api.main import app
from mlops.release_gate import evaluate_release_gates

client = TestClient(app)

def test_no_dummy_fallbacks_in_source():
    src = Path("api/main.py").read_text()
    assert "DummyClassifier" not in src
    assert "DummyRegressor" not in src

def test_health_degraded_and_503_on_missing_model():
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["status"] == "healthy"
    m_path = Path("models/eta_best.joblib")
    bak_path = Path("models/eta_best.joblib.bak")
    shutil.move(str(m_path), str(bak_path))
    try:
        h = client.get("/health")
        assert h.status_code == 503 and h.json()["status"] == "degraded"
        r = client.post("/predict/eta", json={"items": 2, "order_value_inr": 450, "distance_km": 4.2, "prep_time_min": 15, "rider_load": 1.2, "promo_used": 0, "city": "Delhi", "weather": "clear", "payment_mode": "upi"})
        assert r.status_code == 503 and r.json()["detail"]["fallback_used"] is False
    finally:
        shutil.move(str(bak_path), str(m_path))

def test_all_7_endpoints_and_release_gate():
    payload = {"items": 2, "order_value_inr": 450, "distance_km": 4.2, "prep_time_min": 15, "rider_load": 1.2, "promo_used": 0, "city": "Delhi", "weather": "clear", "payment_mode": "upi"}
    assert client.post("/predict/eta", json=payload).status_code == 200
    assert client.post("/predict/cancellation", json=payload).status_code == 200
    assert client.post("/segment/customer", json={"monthly_orders": 8, "avg_order_value_inr": 450, "promo_share": 0.3, "late_night_share": 0.1}).status_code == 200
    assert client.get("/recommend/1").status_code == 200
    assert client.get("/recommend/unseen_cold_user_99999").json()["strategy"] == "cold_start_popularity_ranking"
    assert client.post("/triage/ticket", json={"text": "Order delayed, need refund"}).status_code == 200
    r_ok = client.post("/rag/policy", json={"question": "How long until my cancelled order money comes back?"})
    assert r_ok.status_code == 200 and r_ok.json()["abstained"] is False
    r_ood = client.post("/rag/policy", json={"question": "What is the stock price of Zomato on NSE today?"})
    assert r_ood.status_code == 200 and r_ood.json()["abstained"] is True
    gate = evaluate_release_gates()
    assert gate["passed"] is True, gate
    assert evaluate_release_gates(min_roc_auc=0.99)["passed"] is False
