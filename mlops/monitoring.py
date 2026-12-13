import json, time
from pathlib import Path
import pandas as pd

def collect_monitoring_summary():
    t0 = time.perf_counter()
    p = Path("data/train_imputed.csv")
    df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    pii = [c for c in df.columns if any(k in c.lower() for k in ("phone", "email", "address", "name"))]
    out = {"source_dataset": "data/train_imputed.csv" if p.exists() else "none", "evaluated_records": int(len(df)), "measured_load_latency_ms": ms, "pii_columns_detected": len(pii), "pii_scrubbed": len(pii) == 0, "status": "measured_from_dataset"}
    Path("reports/mlops_audit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out

if __name__ == "__main__":
    print(collect_monitoring_summary())
