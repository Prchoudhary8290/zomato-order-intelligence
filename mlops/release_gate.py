import json
import subprocess
import sys
from pathlib import Path
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

def evaluate_release_gates(
    report_dir="reports",
    model_dir="models",
    min_roc_auc=0.75,
    max_eta_mae=4.15,
    min_rag_citation1=0.85,
    min_rag_recall3=0.90,
    min_abstain_f1=0.95,
    max_api_error_rate=0.0,
    max_p95_ms=155.0
):
    r_dir, m_dir = Path(report_dir), Path(model_dir)
    req_art = [
        "eta_best.joblib", "cancel_best.joblib", "customer_segments.joblib",
        "recommender.joblib", "ticket_triage.joblib", "policy_rag_index.joblib",
        "eta_pytorch.pt", "cancel_pytorch.pt"
    ]
    req_rep = [
        "canonical_run_manifest.json", "master_audit_metrics.json",
        "partA_statistical_audit.json", "partB_metrics.json", "partB3_neural_challenger.json",
        "partC_metrics.json", "partC_recommender_eval.json", "partD_rag_faithfulness.json",
        "partD_triage_holdout.json", "partE_fairness_drift.json",
        "partE_api_load_benchmark.json", "partE_rollback_drill.json"
    ]
    miss_art = [a for a in req_art if not (m_dir / a).exists() or (m_dir / a).stat().st_size == 0]
    miss_rep = [r for r in req_rep if not (r_dir / r).exists()]
    failures = []
    if miss_art:
        failures.append(f"Missing artifacts: {miss_art}")
    if miss_rep:
        failures.append(f"Missing reports: {miss_rep}")

    if (r_dir / "canonical_run_manifest.json").exists():
        man = json.loads((r_dir / "canonical_run_manifest.json").read_text())
        exp_run = man.get("run_id")
        exp_sha = man.get("code_commit_sha")
        for rname in req_rep:
            rp = r_dir / rname
            if rp.exists():
                rdata = json.loads(rp.read_text())
                if rdata.get("run_id") != exp_run or rdata.get("code_commit_sha") != exp_sha:
                    failures.append(f"Stale report metadata in {rname}")

    if not miss_art:
        try:
            sample = pd.DataFrame([{
                "items": 2, "order_value_inr": 450, "distance_km": 4.2,
                "prep_time_min": 15, "rider_load": 1.2, "promo_used": 0,
                "city": "Delhi", "weather": "clear", "payment_mode": "upi"
            }])
            _ = float(joblib.load(m_dir / "eta_best.joblib")["pipeline"].predict(sample)[0])
            _ = float(joblib.load(m_dir / "cancel_best.joblib")["pipeline"].predict_proba(sample)[0, 1])
        except Exception as exc:
            failures.append(f"Model smoke test failed: {exc}")

    if (r_dir / "partB_metrics.json").exists():
        b = json.loads((r_dir / "partB_metrics.json").read_text())
        roc = b.get("cancellation_classification", {}).get("roc_auc", 0.0)
        mae = b.get("eta_regression", {}).get("mae", 999.0)
        if roc < min_roc_auc:
            failures.append(f"Cancel ROC-AUC {roc} < {min_roc_auc}")
        if mae > max_eta_mae:
            failures.append(f"ETA MAE {mae} > {max_eta_mae}")

    if (r_dir / "partD_rag_faithfulness.json").exists():
        d = json.loads((r_dir / "partD_rag_faithfulness.json").read_text())
        c1 = d.get("citation_correctness_at_1", 0.0)
        r3 = d.get("recall_at_3", 0.0)
        af1 = d.get("abstention_metrics", {}).get("abstention_f1", 0.0)
        if c1 < min_rag_citation1:
            failures.append(f"RAG Citation@1 {c1} < {min_rag_citation1}")
        if r3 < min_rag_recall3:
            failures.append(f"RAG Recall@3 {r3} < {min_rag_recall3}")
        if af1 < min_abstain_f1:
            failures.append(f"RAG Abstention F1 {af1} < {min_abstain_f1}")

    if (r_dir / "partE_api_load_benchmark.json").exists():
        lb = json.loads((r_dir / "partE_api_load_benchmark.json").read_text())
        if lb.get("overall_error_rate", 1.0) > max_api_error_rate:
            failures.append("API load benchmark error rate exceeded")
        ep_p95s = [v.get("p95_ms", 0.0) for v in lb.get("endpoints", {}).values()]
        max_ep_p95 = max(ep_p95s) if ep_p95s else 0.0
        if max_ep_p95 > max_p95_ms:
            failures.append(f"Endpoint p95 latency {max_ep_p95}ms > {max_p95_ms}ms SLO")

    if (r_dir / "partE_fairness_drift.json").exists():
        fd = json.loads((r_dir / "partE_fairness_drift.json").read_text())
        if not fd.get("fairness_slices", {}).get("fairness_pass", False):
            failures.append("Fairness disparity gate failed")
        if fd.get("drift_monitoring", {}).get("drift_status") != "OK":
            failures.append("Drift monitoring alert active")

    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        sha = "unknown"
    return {"passed": len(failures) == 0, "failures": failures, "missing": miss_rep, "missing_artifacts": miss_art, "commit_sha": sha}

if __name__ == "__main__":
    res = evaluate_release_gates()
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["passed"] else 1)
