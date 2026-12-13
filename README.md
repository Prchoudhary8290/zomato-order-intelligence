# Zomato Order Intelligence Platform

End-to-end ML, hybrid BM25+TF-IDF RAG support, and MLOps serving platform built on real order, customer, interaction, and policy datasets.

## Project Structure
- `data/`: Cleaned Part A datasets (`train_imputed.csv`, `test_imputed.csv`, `customers.csv`, `interactions.csv`, `tickets.csv`, `anomaly_truth.csv`, `help_center.json`, `golden_set.json`).
- `scripts/fix_all_and_retrain.py`: Unified real-data training pipeline for Part B (ETA & Cancellation HGB + MLP challengers), Part C (K-Means Segmentation, Recommender, IsolationForest Anomaly Detection), and Part D (Policy RAG + Ticket Triage).
- `scripts/polish_partD_partE.py`: Hybrid BM25 + TF-IDF Reciprocal Rank Fusion (RRF) RAG evaluation with citation guardrails, plus Part E fairness slice and covariate drift audit.
- `scripts/partE_release_audit.py` & `mlops/release_gate.py`: Automated artifact contract and quality gate verification.
- `api/main.py`: FastAPI production inference service (`/health`, `/predict/eta`, `/predict/cancellation`, `/segment/customer`, `/recommend/{user_id}`, `/triage/ticket`, `/rag/policy`).

## Reproduction & Verification Commands
1. `pip install -r requirements.txt`
2. `python3 scripts/fix_all_and_retrain.py`
3. `python3 scripts/polish_partD_partE.py`
4. `PYTHONPATH=. python3 scripts/partE_release_audit.py`
5. `PYTHONPATH=. uvicorn api.main:app --host 127.0.0.1 --port 8000`

## Key Evaluation Results (Real Part A Splits)
- **ETA Prediction (Part B1 & B3):** HGB `MAE = 4.01 min` | MLP Challenger `MAE = 3.92 min` (`9,568` train / `2,392` test rows).
- **Cancellation Risk (Part B2 & B3):** HGB `ROC-AUC = 0.760` | MLP Challenger `ROC-AUC = 0.753`.
- **Customer Intelligence (Part C):** `1,000` customers segmented (`Silhouette = 0.316`), `19,694` interactions indexed, `125/126` anomalies matched.
- **Support RAG & Triage (Part D):** `18` policy docs indexed with hybrid TF-IDF + BM25 + RRF (`Recall@3 = 0.75` on `16` golden queries, `100%` grounded citations) and `600` tickets classified.
- **MLOps & Responsible AI (Part E):** All `6` `.joblib` artifacts verified by release gate; fairness parity and covariate drift audits saved in `reports/partE_fairness_drift.json`.
