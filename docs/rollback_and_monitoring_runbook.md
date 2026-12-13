# Production Monitoring, Alerts & Rollback Runbook

## Service Level Objectives (SLOs)
- Availability: >= 99.5% (`GET /health` returns HTTP 200 `status=healthy`)
- Latency: p95 <= 150 ms, p99 <= 250 ms across all 7 inference endpoints
- Error Rate: 0% 5xx under steady concurrency; HTTP 503 `status=degraded` if any artifact is missing or corrupt

## Automated Drift & Fairness Alerts
- Covariate Drift: Kolmogorov-Smirnov test p-value < 0.01 or PSI > 0.20 triggers retraining alert
- Fairness Disparity: Max city ETA MAE disparity > 1.5 min blocks release gate
- Quality Gates: ETA MAE <= 4.15 min, Cancel ROC-AUC >= 0.75, RAG Citation@1 >= 0.80, Recall@3 >= 0.90

## Rollback Procedure
1. Detect degradation via `GET /health` (503 degraded) or `python scripts/partE_release_audit.py` (exit code 1).
2. Restore last verified release tag/commit (`git checkout <last_green_sha> -- models/ reports/`).
3. Re-run `pytest -v tests/test_end_to_end.py` and `python scripts/partE_release_audit.py`.
4. Confirm `GET /health` returns HTTP 200 `artifacts_ready=true` before re-enabling traffic.
