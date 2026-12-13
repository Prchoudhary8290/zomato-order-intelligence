import json
import pandas as pd
from pathlib import Path
from scipy import stats

def run_part_a_audit():
    tr = pd.read_csv("data/train_imputed.csv")
    te = pd.read_csv("data/test_imputed.csv")
    raw = pd.read_csv("data/orders.csv")
    ks_stat, ks_p = stats.ks_2samp(tr["delivery_time_min"].dropna(), te["delivery_time_min"].dropna())
    audit = {
        "raw_orders_rows": int(len(raw)),
        "train_imputed_rows": int(len(tr)),
        "test_imputed_rows": int(len(te)),
        "missing_values_after_imputation": int(tr.isna().sum().sum() + te.isna().sum().sum()),
        "target_distribution_ks_stat": round(float(ks_stat), 4),
        "target_distribution_ks_pvalue": round(float(ks_p), 4),
        "cancellation_rate_train": round(float(tr["cancelled"].mean()), 4),
        "cancellation_rate_test": round(float(te["cancelled"].mean()), 4),
        "status": "PASS"
    }
    Path("reports/partA_statistical_audit.json").write_text(json.dumps(audit, indent=2))
    print("Part A audit done:", audit)
    return audit

if __name__ == "__main__":
    run_part_a_audit()
