import unittest
from fastapi.testclient import TestClient
from api.main import app


class TestZomatoOrderIntelligenceAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["models_loaded"])

    def test_eta_and_cancel_endpoints(self):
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
        r_eta = self.client.post("/predict/eta", json=payload)
        self.assertEqual(r_eta.status_code, 200)
        self.assertGreater(r_eta.json()["eta_minutes"], 0)

        r_can = self.client.post("/predict/cancellation", json=payload)
        self.assertEqual(r_can.status_code, 200)
        prob = r_can.json()["cancellation_probability"]
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_segment_rec_triage_and_rag(self):
        r_seg = self.client.post("/segment/customer", json={
            "monthly_orders": 8.0,
            "avg_order_value_inr": 500.0,
            "promo_share": 0.3,
            "late_night_share": 0.15,
        })
        self.assertEqual(r_seg.status_code, 200)
        self.assertIsInstance(r_seg.json()["cluster_id"], int)

        r_rec = self.client.get("/recommend/U0001?top_k=3")
        self.assertEqual(r_rec.status_code, 200)
        self.assertEqual(len(r_rec.json()["recommendations"]), 3)

        r_tri = self.client.post("/triage/ticket", json={"text": "My order is delayed by 30 minutes"})
        self.assertEqual(r_tri.status_code, 200)
        self.assertIsInstance(r_tri.json()["category"], str)

        r_rag_refuse = self.client.post("/rag/policy", json={"question": "Can I get a cryptocurrency refund?"})
        self.assertEqual(r_rag_refuse.status_code, 200)
        self.assertTrue(r_rag_refuse.json()["refused"])


if __name__ == "__main__":
    unittest.main()
