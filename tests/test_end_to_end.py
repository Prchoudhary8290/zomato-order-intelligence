import json
from pathlib import Path
from fastapi.testclient import TestClient
from api.main import app
from mlops.release_gate import evaluate_release_gates
from mlops.monitoring import collect_monitoring_summary

client = TestClient(app)

def test_release_gate_and_reports():
    res = evaluate_release_gates()
    assert res["passed"] is True
    assert res["missing"] == []
    assert Path("reports/partA_statistical_audit.json").exists()
    assert Path("reports/partE_fairness_drift.json").exists()

def test_monitoring_real_data():
    summary = collect_monitoring_summary()
    assert summary["status"] == "healthy"
    assert summary["data_source"] == "real_part_a_datasets"

def test_all_api_endpoints():
    assert client.get("/health").status_code == 200
    payload = {"items": 2, "order_value_inr": 450, "distance_km": 4.2, "prep_time_min": 15, "rider_load": 1.2, "promo_used": 0, "city": "Delhi", "weather": "clear", "payment_mode": "upi"}
    assert client.post("/predict/eta", json=payload).status_code == 200
    assert client.post("/predict/cancellation", json=payload).status_code == 200
    assert client.post("/segment/customer", json={"monthly_orders": 8, "avg_order_value_inr": 450, "promo_share": 0.3, "late_night_share": 0.1}).status_code == 200
    assert client.get("/recommend/1").status_code == 200
    assert client.post("/triage/ticket", json={"text": "My order is late and food is cold"}).status_code == 200
    assert client.post("/rag/policy", json={"question": "How long until my cancelled order money comes back?"}).status_code == 200
