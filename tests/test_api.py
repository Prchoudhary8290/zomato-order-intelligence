from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health_and_info():
    h = client.get("/health")
    assert h.status_code == 200
    hj = h.json()
    assert isinstance(hj, dict) and len(hj) > 0
    assert client.get("/info").status_code == 200
    assert client.get("/").status_code == 200

def test_predictions_and_rag():
    eta = client.post("/predict/eta", json={"order_id": "ORD_1", "distance_km": 4.5, "prep_time_min": 15})
    assert eta.status_code == 200
    assert isinstance(eta.json(), dict) and len(eta.json()) > 0

    c1 = client.post("/predict/cancellation", json={"order_id": "ORD_1", "order_value": 350.0, "is_cod": 0})
    c2 = client.post("/predict/cancel", json={"order_id": "ORD_1", "order_value": 350.0, "is_cod": 0})
    assert c1.status_code == 200 and c2.status_code == 200

    seg = client.post("/segment/customer", json={"customer_id": "CUST_1", "monthly_orders": 6, "avg_order_value": 420.0, "distance_km": 3.2})
    assert seg.status_code == 200

    tri = client.post("/triage/ticket", json={"text": "Rider is delayed by 30 minutes"})
    assert tri.status_code == 200

    rag_ok = client.post("/rag/policy", json={"question": "What is the late delivery refund policy?"})
    assert rag_ok.status_code == 200
    assert isinstance(rag_ok.json(), dict) and len(rag_ok.json()) > 0
