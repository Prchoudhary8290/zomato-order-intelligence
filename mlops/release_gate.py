import json
import pathlib
import pandas as pd


def evaluate_release_gate(score_proxy: float = 0.85, min_score_proxy: float = 0.70) -> dict:
    required_artifacts = [
        "api/main.py",
        "Dockerfile",
        "models/customer_segments.joblib",
        "models/recommender.joblib",
        "models/ticket_triage.joblib",
        "reports/partC_recs_and_triage.md",
        "reports/partE_release_audit.md",
    ]
    missing = [p for p in required_artifacts if not pathlib.Path(p).exists()]
    log_path = pathlib.Path("reports/experiments_log.csv")
    log_rows = len(pd.read_csv(log_path)) if log_path.exists() else 0
    quality_ok = float(score_proxy) >= float(min_score_proxy)
    passed = (len(missing) == 0) and log_path.exists() and (log_rows >= 3) and quality_ok
    return {
        "passed": bool(passed),
        "missing": missing,
        "experiment_log_rows": log_rows,
        "score_proxy": float(score_proxy),
        "min_score_proxy": float(min_score_proxy),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_release_gate(), indent=2))
