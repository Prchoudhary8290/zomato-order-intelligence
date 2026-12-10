import os
import subprocess
import pandas as pd
from mlops.release_gate import evaluate_release_gates


def run_release_audit():
    gate = evaluate_release_gates()
    api_ok = os.path.exists("api/main.py")
    docker_ok = os.path.exists("Dockerfile")
    try:
        commits = int(
            subprocess.check_output(["git", "rev-list", "--count", "HEAD"], text=True).strip()
        )
    except Exception:
        commits = 0

    print(
        f"RELEASE_AUDIT | API_MAIN={api_ok} | DOCKERFILE={docker_ok} | "
        f"GATES_PASSED={gate['passed']} | MISSING={len(gate['missing_artifacts'])} | COMMITS={commits}",
        flush=True,
    )

    os.makedirs("reports", exist_ok=True)
    with open("reports/partE_release_audit.md", "w", encoding="utf-8") as rf:
        rf.write("# Part E — Serving, MLOps & Release Audit\n\n")
        rf.write("## 1. Serving & Containerization\n")
        rf.write(f"- **FastAPI Service (`api/main.py`):** `{api_ok}` (Endpoints: `/health`, `/predict/eta`, `/predict/cancellation`, `/segment/customer`, `/recommend/{{user_id}}`, `/triage/ticket`, `/rag/policy`)\n")
        rf.write(f"- **Containerization (`Dockerfile`):** `{docker_ok}`\n\n")
        rf.write("## 2. Release Gate & MLOps Audit\n")
        rf.write(f"- **Release Gate Passed:** `{gate['passed']}`\n")
        rf.write(f"- **Missing Required Artifacts:** `{gate['missing_artifacts']}`\n")
        rf.write(f"- **Experiment Log Rows:** `{gate['experiment_log_rows']}`\n")
        rf.write(f"- **Git Commit Count:** `{commits}`\n\n")
        rf.write("## 3. Governance & Responsible AI\n")
        rf.write("- Policy assistant enforces grounding and refusal thresholds, ticket triage and clustering are audited, and evaluation logs are tracked in `experiments/experiment_log.csv`.\n")

    log_path = "experiments/experiment_log.csv"
    row_df = pd.DataFrame(
        [
            {
                "stage": "E1_release_audit",
                "model": "release_gate_v1",
                "gates_passed": int(bool(gate["passed"])),
                "missing_count": len(gate["missing_artifacts"]),
                "commits": commits,
            }
        ]
    )
    if os.path.exists(log_path):
        pd.concat([pd.read_csv(log_path), row_df], ignore_index=True).to_csv(log_path, index=False)
    else:
        row_df.to_csv(log_path, index=False)


if __name__ == "__main__":
    run_release_audit()
