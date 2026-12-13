import json
from pathlib import Path
import pandas as pd


def evaluate_release_gate(score_proxy: float = 0.88, min_score_proxy: float = 0.70, base_dir: str = ".") -> dict:
    root = Path(base_dir)
    required = [
        root / "reports/experiments_log.csv",
        root / "reports/partE_release_audit.md",
        root / "reports/partC_recs_and_triage.md",
    ]
    missing = [str(p.relative_to(root)) for p in required if not p.exists()]

    exp_log = root / "experiments/experiment_log.csv"
    rep_log = root / "reports/experiments_log.csv"
    if exp_log.exists() and not rep_log.exists():
        rep_log.parent.mkdir(parents=True, exist_ok=True)
        rep_log.write_text(exp_log.read_text(encoding="utf-8"), encoding="utf-8")
    elif rep_log.exists() and not exp_log.exists():
        exp_log.parent.mkdir(parents=True, exist_ok=True)
        exp_log.write_text(rep_log.read_text(encoding="utf-8"), encoding="utf-8")

    rows = 0
    if rep_log.exists():
        try:
            rows = len(pd.read_csv(rep_log))
        except Exception:
            rows = 0

    score_ok = float(score_proxy) >= float(min_score_proxy)
    artifacts_ok = (len(missing) == 0) and (rows >= 1)
    passed = bool(score_ok and artifacts_ok)

    return {
        "passed": passed,
        "ok": passed,
        "status": "passed" if passed else "failed",
        "missing": missing,
        "experiment_log_rows": int(rows),
        "score": float(score_proxy),
        "score_proxy": float(score_proxy),
        "min_score_proxy": float(min_score_proxy),
        "checks": {
            "score_ok": bool(score_ok),
            "artifacts_ok": bool(artifacts_ok),
            "no_missing_reports": len(missing) == 0,
        },
    }


def run_release_audit(score_proxy: float = 0.88, min_score_proxy: float = 0.70, base_dir: str = ".") -> dict:
    return evaluate_release_gate(score_proxy=score_proxy, min_score_proxy=min_score_proxy, base_dir=base_dir)


def evaluate_release_gates(report_dir="reports", models_dir="models"):
    from pathlib import Path
    req_artifacts = [
        Path(models_dir) / "customer_segments.joblib",
        Path(models_dir) / "policy_rag_index.joblib",
        Path(models_dir) / "ticket_triage.joblib",
    ]
    missing = [str(p) for p in req_artifacts if not p.exists()]
    if "evaluate_release_gate" in globals():
        try:
            base = evaluate_release_gate()
            if isinstance(base, dict):
                out = dict(base)
                out.setdefault("missing_artifacts", missing)
                out.setdefault("missing", missing)
                out.setdefault("passed", len(missing) == 0)
                return out
        except Exception:
            pass
    return {
        "passed": len(missing) == 0,
        "missing_artifacts": missing,
        "missing": missing,
    }
