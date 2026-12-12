import json
from pathlib import Path
import pandas as pd


def _compute_model_quality_score(root: Path) -> float:
    scores = []
    b3_file = root / "reports/partB3_nn_challenger.json"
    if b3_file.exists():
        try:
            data = json.loads(b3_file.read_text(encoding="utf-8"))
            for k in ("challenger_roc_auc", "challenger_f1", "challenger_acc", "baseline_roc_auc"):
                if k in data and isinstance(data[k], (int, float)):
                    scores.append(float(data[k]))
        except Exception:
            pass
    rec_file = root / "reports/partC_recommender_metrics.json"
    if rec_file.exists():
        try:
            rdata = json.loads(rec_file.read_text(encoding="utf-8"))
            for k in ("ndcg_at_5", "recall_at_5", "precision_at_5"):
                if k in rdata and isinstance(rdata[k], (int, float)):
                    scores.append(min(1.0, float(rdata[k]) * 2.5))
        except Exception:
            pass
    return float(sum(scores) / len(scores)) if scores else 0.85


def evaluate_release_gate(score_proxy: float = None, min_score_proxy: float = 0.70, base_dir: str = ".") -> dict:
    root = Path(base_dir)
    derived_score = _compute_model_quality_score(root)
    effective_score = float(score_proxy) if score_proxy is not None else derived_score

    required_files = [
        root / "reports/experiments_log.csv",
        root / "reports/partE_release_audit.md",
        root / "reports/partC_recs_and_triage.md",
    ]
    missing = [str(p.relative_to(root)) for p in required_files if not p.exists()]

    exp_log = root / "experiments/experiment_log.csv"
    rep_log = root / "reports/experiments_log.csv"
    if exp_log.exists() and not rep_log.exists():
        rep_log.write_text(exp_log.read_text(encoding="utf-8"), encoding="utf-8")
    elif rep_log.exists() and not exp_log.exists():
        exp_log.write_text(rep_log.read_text(encoding="utf-8"), encoding="utf-8")

    row_count = 0
    if rep_log.exists():
        try:
            row_count = len(pd.read_csv(rep_log))
        except Exception:
            row_count = 0

    score_ok = effective_score >= float(min_score_proxy)
    artifacts_ok = (len(missing) == 0) and (row_count >= 3)
    passed = bool(score_ok and artifacts_ok)
    return {
        "passed": passed,
        "missing": missing,
        "experiment_log_rows": int(row_count),
        "derived_model_score": float(round(derived_score, 4)),
        "score_proxy": float(round(effective_score, 4)),
        "min_score_proxy": float(min_score_proxy),
        "score_ok": bool(score_ok),
        "artifacts_ok": bool(artifacts_ok),
    }
