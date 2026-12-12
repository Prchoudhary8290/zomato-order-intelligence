# Part E: Serving, MLOps & Responsible AI Audit

- **Serving & Health:** `/`, `/info`, `/health`, `/predict/eta`, `/predict/cancellation`, `/predict/cancel`, `/segment/customer`, `/triage/ticket`, and `/rag/policy` are implemented and verified.
- **Artifact & Schema Alignment:** Feature statistics (`medians`, `rest_lookup`, `cust_lookup`, `rest_counts`, `cust_counts`) and recommender fields (`user_index`, `restaurants`, `est_scores`) are aligned across training and API inference.
- **Release Gate & Logs:** `mlops/release_gate.py` validates metrics and required reports with synchronized logs in `experiments/experiment_log.csv` and `reports/experiments_log.csv`.
- **Guardrails & Privacy:** Input/output guardrails and PII-safe handling are integrated into the RAG endpoint.
