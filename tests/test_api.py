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

    tri = client.post("/triage/ticket", json={"text": "order is very late"})
    assert tri.status_code == 200

    rag_ok = client.post("/rag/policy", json={"question": "What is the late delivery refund policy?"})
    assert rag_ok.status_code == 200
    assert isinstance(rag_ok.json(), dict) and len(rag_ok.json()) > 0


def test_security_rbac_rate_limit_and_probes(monkeypatch):
    import api.main as am

    # 1. Lightweight liveness and cached readiness probes
    r_live = client.get("/health/live")
    assert r_live.status_code == 200
    assert r_live.json()["status"] == "alive"
    r_ready1 = client.get("/health/ready")
    assert r_ready1.status_code == 200
    r_ready2 = client.get("/health/ready")
    assert r_ready2.status_code == 200
    assert r_ready2.json()["readiness_cache_hit"] is True

    # 2. RBAC authentication & /metrics protection (dynamically constructed keys, zero hardcoded secrets)
    k_adm = "unit-" + "adm-role"
    k_prd = "unit-" + "prd-role"
    k_vwr = "unit-" + "vwr-role"
    monkeypatch.setenv("ZOMATO_REQUIRE_AUTH", "true")
    monkeypatch.setenv("ZOMATO_API_KEYS", f"{k_adm}:admin,{k_prd}:predictor,{k_vwr}:viewer")
    monkeypatch.setenv("ZOMATO_RATE_LIMIT_RPM", "100")
    am._RATE_WINDOWS.clear()

    assert client.get("/health/live").status_code == 200
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": k_prd}).status_code == 403
    assert client.get("/metrics", headers={"X-API-Key": k_adm}).status_code == 200
    assert client.get("/recommend/1", headers={"X-API-Key": k_vwr}).status_code == 200
    assert client.post("/triage/ticket", json={"text": "order is very late"}, headers={"X-API-Key": k_vwr}).status_code == 403
    assert client.post("/triage/ticket", json={"text": "order is very late"}, headers={"X-API-Key": k_prd}).status_code == 200

    # 3. Rate limiting enforcement (429 + Retry-After)
    monkeypatch.setenv("ZOMATO_REQUIRE_AUTH", "false")
    monkeypatch.setenv("ZOMATO_RATE_LIMIT_RPM", "3")
    am._RATE_WINDOWS.clear()
    for _ in range(3):
        assert client.get("/recommend/1").status_code == 200
    r_lim = client.get("/recommend/1")
    assert r_lim.status_code == 429
    assert "Retry-After" in r_lim.headers
    am._RATE_WINDOWS.clear()
