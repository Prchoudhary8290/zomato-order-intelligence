# Production Monitoring, Drift Alerting & Rollback Runbook

## Service Level Objectives (SLOs)
- Availability: >= 99.5% (`GET /health` returns HTTP 200 `status=healthy`)
- Latency Budget: p50 <= 50 ms, p95 <= 150 ms, p99 <= 250 ms across all 7 inference endpoints
- Error Budget: 0% 5xx under load; HTTP 503 `status=degraded` if any model artifact is missing or corrupt
- Observability: Structured JSON logs with `X-Request-ID` on every request + real-time telemetry at `GET /metrics`

## Drift & Fairness Alert Thresholds + Ownership
- Alert Owner: MLOps On-Call (`mlops-oncall@zomato-intel.internal`) & Lead Data Scientist
- Covariate Drift Trigger: KS test p-value < 0.01 or PSI > 0.20 on `distance_km` / `prep_time_min` -> page owner and trigger retraining
- Fairness Disparity Trigger: Max city ETA MAE disparity > 1.5 min -> block release gate
- Quality Gates: ETA MAE <= 4.15 min, Cancel ROC-AUC >= 0.75, RAG Citation@1 >= 0.85, RAG Recall@3 >= 0.90, Abstention F1 >= 0.95

## Rollback Procedure (Verified in `reports/partE_rollback_drill.json`)
1. Detect failure via `GET /health` (503 degraded), `/metrics` 5xx spike, or `python scripts/partE_release_audit.py` (exit 1).
2. Restore last green artifact commit: `git checkout <last_green_sha> -- models/ reports/`.
3. Re-run `PYTHONPATH=. pytest -v tests/test_end_to_end.py` and `PYTHONPATH=. python scripts/partE_release_audit.py`.
4. Verify `GET /health` returns HTTP 200 `artifacts_ready=true` before restoring traffic.
