import os
import json
import pandas as pd


def evaluate_release_gates(min_score_proxy: float = 0.70) -> dict:
    required_artifacts = [
        "api/main.py",
        "Dockerfile",
        "models/customer_segments.joblib",
        "models/recommender.joblib",
        "models/ticket_triage.joblib",
        "reports/partC_customer_intelligence.md",
        "reports/partC_recs_and_triage.md",
        "reports/partD_policy_rag.md",
    ]
    missing = [p for p in required_artifacts if not os.path.exists(p)]
    log_exists = os.path.exists("experiments/experiment_log.csv")
    log_rows = len(pd.read_csv("experiments/experiment_log.csv")) if log_exists else 0

    passed = (len(missing) == 0) and log_exists and (log_rows >= 3)
    return {
        "passed": passed,
        "missing_artifacts": missing,
        "experiment_log_rows": log_rows,
        "threshold": min_score_proxy,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_release_gates(), indent=2))
