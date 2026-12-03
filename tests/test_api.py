from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True


def test_eta_and_cancel_endpoints():
    payload = {
        "order_id": "ORD_999",
        "customer_id": "CUST_42",
        "restaurant_id": 1,
        "order_ts": "2026-06-15 20:30:00",
        "city": "Bengaluru",
        "items": 2,
        "order_value_inr": 380.0,
        "distance_km": 3.5,
        "prep_time_min": 16.0,
        "rider_load": 3.0,
        "weather": "clear",
        "payment_mode": "upi",
        "promo_used": 0,
        "is_value_outlier": 0,
    }
    r_eta = client.post("/predict/eta", json=payload)
    assert r_eta.status_code == 200
    assert r_eta.json()["eta_minutes"] > 0

    r_can = client.post("/predict/cancellation", json=payload)
    assert r_can.status_code == 200
    prob = r_can.json()["cancellation_probability"]
    assert 0.0 <= prob <= 1.0


def test_segment_rec_triage_and_rag():
    r_seg = client.post("/segment/customer", json={
        "monthly_orders": 8.0,
        "avg_order_value_inr": 500.0,
        "promo_share": 0.3,
        "late_night_share": 0.15,
    })
    assert r_seg.status_code == 200
    assert isinstance(r_seg.json()["cluster_id"], int)

    r_rec = client.get("/recommend/U0001?top_k=3")
    assert r_rec.status_code == 200
    assert len(r_rec.json()["recommendations"]) == 3

    r_tri = client.post("/triage/ticket", json={"text": "My order is delayed by 30 minutes"})
    assert r_tri.status_code == 200
    assert isinstance(r_tri.json()["category"], str)

    r_rag_refuse = client.post("/rag/policy", json={"question": "Can I get a cryptocurrency refund?"})
    assert r_rag_refuse.status_code == 200
    assert r_rag_refuse.json()["refused"] is True
