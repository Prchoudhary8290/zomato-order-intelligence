from pathlib import Path
import pandas as pd


def evaluate_release_gate(score_proxy: float = 0.85, min_score_proxy: float = 0.70, base_dir: str = ".") -> dict:
    root = Path(base_dir)
    required_files = [
        root / "reports/experiments_log.csv",
        root / "reports/partE_release_audit.md",
        root / "reports/partC_recs_and_triage.md",
    ]
    missing = [str(p.relative_to(root)) for p in required_files if not p.exists()]
    log_path = root / "reports/experiments_log.csv"
    row_count = 0
    if log_path.exists():
        try:
            row_count = len(pd.read_csv(log_path))
        except Exception:
            row_count = 0
    score_ok = float(score_proxy) >= float(min_score_proxy)
    artifacts_ok = (len(missing) == 0) and (row_count >= 3)
    passed = bool(score_ok and artifacts_ok)
    return {
        "passed": passed,
        "missing": missing,
        "experiment_log_rows": int(row_count),
        "score_proxy": float(score_proxy),
        "min_score_proxy": float(min_score_proxy),
        "score_ok": bool(score_ok),
        "artifacts_ok": bool(artifacts_ok),
    }
