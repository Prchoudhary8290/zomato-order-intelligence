# Zomato Order Intelligence Platform

**Canonical Run ID:** `run_20261214T180040Z_1043442` | **Code Commit SHA:** `1043442c951f137352733699d79f908561049755` | **Timestamp (UTC):** `2026-12-14T18:00:40.333197+00:00`

## Verified Benchmark Summary (Single Canonical Run)

| Module | Key Metrics | Artifact / Report |
| :--- | :--- | :--- |
| **A. Data Foundation** | 12,400 rows, 0 missing post-imputation, 0 train/test ID overlap, KS p=0.7826 | `reports/partA_statistical_audit.json` |
| **B1. ETA Regression** | Primary HGB MAE `4.0111` min, MedAE `3.2553`, P95 `9.9801`, R2 `0.8192` + city/distance/weather/load slices & SVG plots | `reports/partB_metrics.json`, `reports/plots/` |
| **B2. Cancellation** | ROC-AUC `0.7891`, PR-AUC `0.2289`, Recall `0.4567`, F1 `0.3021`, Brier `0.046`, ECE `0.0152`, val-only cost-optimal threshold `0.11` | `reports/partB_metrics.json` |
| **B3. PyTorch Challengers** | ETA PyTorch MAE `3.9517` vs HGB `4.0111`; Cancel PyTorch ROC-AUC `0.7911` vs HGB `0.7891` (evaluated on quality, latency, size & ECE) | `reports/partB3_neural_challenger.json` |
| **C. Customer Intelligence** | Holdout Silhouette `0.4683`, DBI `1.0357`; Hybrid SVD NDCG@5 `0.0118` vs Item-CF `0.0108` vs Pop `0.0013`; cold-start users & items evaluated | `reports/partC_metrics.json`, `reports/partC_recommender_eval.json` |
| **D. RAG & Triage** | 48-question 8-topic golden set: Citation@1 `1.0`, Recall@3 `1.0`, Entailment `0.9573`, Abstention F1 `1.0`; Internal Triage Macro-F1 `1.0` | `reports/partD_rag_faithfulness.json`, `reports/partD_triage_holdout.json` , External 90-ex Holdout Acc `0.9556` / Macro-F1 `0.9561` |
| **E. MLOps & Deployment** | 210 requests across 4 concurrent workers (`0.0` error), zero dummy fallbacks (`503` degraded on missing/corrupt), `/metrics` telemetry, rollback drill `PASS`, SHA-pinned CI + `pip-audit` + secret scan | `reports/partE_api_load_benchmark.json`, `reports/partE_rollback_drill.json`, `docs/rollback_and_monitoring_runbook.md` |

## Reproducible Commands

```bash
# 1. Setup
pip install -r requirements.txt

# 2. Regenerate all models, plots, and canonical reports in one run
PYTHONPATH=. python3 scripts/canonical_checklist_fix.py

# 3. Security scan, tests, and strict release gate
python3 scripts/ci_security_scan.py
PYTHONPATH=. pytest -v tests/test_end_to_end.py
PYTHONPATH=. python3 scripts/partE_release_audit.py

# 4. Serve FastAPI locally
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## Monitoring & Rollback
See `docs/rollback_and_monitoring_runbook.md` for SLOs, drift alert thresholds, alert owner, and verified rollback procedure.
