# Zomato Order Intelligence — API & Release Guide

## Endpoints (`api/main.py`)
- `GET /health` — Service health and loaded model status.
- `POST /predict/eta` — Delivery time prediction (`models/eta_best.joblib`).
- `POST /predict/cancellation` — Order cancellation probability and threshold risk flag (`models/cancel_best.joblib`).
- `POST /segment/customer` — Customer clustering assignment (`models/customer_segments.joblib`).
- `GET /recommend/{user_id}` — Top-K restaurant recommendations (`models/recommender.joblib`).
- `POST /triage/ticket` — Support ticket category classification (`models/ticket_triage.joblib`).
- `POST /rag/policy` — Grounded policy retrieval with refusal guardrails (`models/policy_rag_index.joblib`).
