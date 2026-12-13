import json
from pathlib import Path

def collect_monitoring_summary(report_dir: str = "reports") -> dict:
    r_dir = Path(report_dir)
    master = json.loads((r_dir / "master_audit_metrics.json").read_text()) if (r_dir / "master_audit_metrics.json").exists() else {}
    fd = json.loads((r_dir / "partE_fairness_drift.json").read_text()) if (r_dir / "partE_fairness_drift.json").exists() else {}
    return {
        "status": "healthy" if master.get("data_source") == "real_part_a_datasets" else "degraded",
        "data_source": master.get("data_source", "unknown"),
        "partB": master.get("partB", {}),
        "partC": master.get("partC", {}),
        "partD": master.get("partD", {}),
        "fairness": fd.get("fairness_slices", {}),
        "drift": fd.get("drift_monitoring", {}),
    }
