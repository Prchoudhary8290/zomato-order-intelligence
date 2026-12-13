import json
import subprocess
from pathlib import Path
import joblib
import pandas as pd

def evaluate_release_gates(report_dir: str = "reports", model_dir: str = "models", min_roc_auc: float = 0.70, max_eta_mae: float = 5.0, min_rag_recall3: float = 0.65) -> dict:
    r_dir = Path(report_dir)
    m_dir = Path(model_dir)
    required_artifacts = [
        "eta_best.joblib", "cancel_best.joblib", "customer_segments.joblib",
        "recommender.joblib", "ticket_triage.joblib", "policy_rag_index.joblib", "eta_pytorch.pt"
    ]
    required_reports = [
        "partA_statistical_audit.json", "partB_metrics.json", "partB3_neural_challenger.json",
        "partC_metrics.json", "partC_recommender_eval.json", "partD_rag_faithfulness.json",
        "partD_triage_holdout.json", "partE_fairness_drift.json", "partE_api_load_benchmark.json"
    ]
    missing_artifacts = [a for a in required_artifacts if not (m_dir / a).exists() or (m_dir / a).stat().st_size == 0]
    missing_reports = [r for r in required_reports if not (r_dir / r).exists()]

    failures = []
    if missing_artifacts:
        failures.append(f"Missing/empty artifacts: {missing_artifacts}")
    if missing_reports:
        failures.append(f"Missing reports: {missing_reports}")

    # Load & inference smoke test
    if not missing_artifacts:
        try:
            eta_art = joblib.load(m_dir / "eta_best.joblib")
            cancel_art = joblib.load(m_dir / "cancel_best.joblib")
            sample = pd.DataFrame([{"items": 2, "order_value_inr": 450, "distance_km": 4.2, "prep_time_min": 15, "rider_load": 1.2, "promo_used": 0, "city": "Delhi", "weather": "clear", "payment_mode": "upi"}])
            _ = float(eta_art["pipeline"].predict(sample)[0])
            _ = float(cancel_art["pipeline"].predict_proba(sample)[0, 1])
        except Exception as e:
            failures.append(f"Model load/inference smoke test failed: {e}")

    # Metric threshold enforcement
    if (r_dir / "partB_metrics.json").exists():
        b = json.loads((r_dir / "partB_metrics.json").read_text())
        roc = b.get("cancellation_classification", {}).get("roc_auc", 0.0)
        mae = b.get("eta_regression", {}).get("mae", 999.0)
        if roc < min_roc_auc:
            failures.append(f"Cancellation ROC-AUC {roc} < {min_roc_auc}")
        if mae > max_eta_mae:
            failures.append(f"ETA MAE {mae} > {max_eta_mae}")

    if (r_dir / "partD_rag_faithfulness.json").exists():
        d = json.loads((r_dir / "partD_rag_faithfulness.json").read_text())
        r3 = d.get("recall_at_3", 0.0)
        if r3 < min_rag_recall3:
            failures.append(f"RAG Recall@3 {r3} < {min_rag_recall3}")

    if (r_dir / "partE_fairness_drift.json").exists():
        fd = json.loads((r_dir / "partE_fairness_drift.json").read_text())
        if not fd.get("fairness_slices", {}).get("fairness_pass", False):
            failures.append("Fairness slice disparity gate failed")
        if fd.get("drift_monitoring", {}).get("drift_status") != "OK":
            failures.append("Covariate drift status not OK")

    try:
        commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit_sha = "unknown"

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "missing": missing_reports,
        "missing_artifacts": missing_artifacts,
        "commit_sha": commit_sha,
        "thresholds": {"min_roc_auc": min_roc_auc, "max_eta_mae": max_eta_mae, "min_rag_recall3": min_rag_recall3}
    }

if __name__ == "__main__":
    print(json.dumps(evaluate_release_gates(), indent=2))
