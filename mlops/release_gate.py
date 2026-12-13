from pathlib import Path
import json

REQUIRED_ARTIFACTS = [
    "models/eta_best.joblib",
    "models/cancel_best.joblib",
    "models/customer_segments.joblib",
    "models/recommender.joblib",
    "models/ticket_triage.joblib",
    "models/policy_rag_index.joblib",
]

def evaluate_release_gates(report_dir: str = "reports", models_dir: str = "models") -> dict:
    m_dir = Path(models_dir)
    expected = [
        m_dir / "eta_best.joblib",
        m_dir / "cancel_best.joblib",
        m_dir / "customer_segments.joblib",
        m_dir / "recommender.joblib",
        m_dir / "ticket_triage.joblib",
        m_dir / "policy_rag_index.joblib",
    ]
    missing = [str(p) for p in expected if not p.exists()]
    metrics_file = Path(report_dir) / "master_audit_metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    passed = len(missing) == 0 and metrics.get("data_source") == "real_part_a_datasets"
    return {
        "passed": passed,
        "missing": missing,
        "missing_artifacts": missing,
        "metrics": metrics
    }

def evaluate_release_gate(score_proxy: float = 0.88, min_score_proxy: float = 0.70, base_dir: str = ".") -> dict:
    return evaluate_release_gates(report_dir=str(Path(base_dir) / "reports"), models_dir=str(Path(base_dir) / "models"))

def run_release_audit(score_proxy: float = 0.88, min_score_proxy: float = 0.70, base_dir: str = ".") -> dict:
    return evaluate_release_gates(report_dir=str(Path(base_dir) / "reports"), models_dir=str(Path(base_dir) / "models"))
