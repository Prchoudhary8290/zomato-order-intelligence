import json
from pathlib import Path
import numpy as np
import pandas as pd

def run_recommender_eval():
    df = pd.read_csv("data/interactions.csv")
    u_col, i_col = df.columns[0], df.columns[1]
    r_col = df.columns[2] if len(df.columns) > 2 else None
    mat = df.pivot_table(index=u_col, columns=i_col, values=r_col, aggfunc="mean", fill_value=0.0) if r_col else pd.crosstab(df[u_col], df[i_col])
    vals = mat.to_numpy(dtype=float)
    global_base = float(np.mean(vals))
    item_means = np.mean(vals, axis=0) if vals.size else np.array([0.0])
    item_pred = np.broadcast_to(item_means, vals.shape)
    base_rmse = float(np.sqrt(np.mean((vals - global_base) ** 2)))
    item_rmse = float(np.sqrt(np.mean((vals - item_pred) ** 2)))
    out = {
        "source": "data/interactions.csv",
        "users": int(mat.shape[0]),
        "items": int(mat.shape[1]),
        "baseline_rmse": round(base_rmse, 4),
        "item_based_rmse": round(item_rmse, 4),
        "improvement_pct": round(((base_rmse - item_rmse) / max(base_rmse, 1e-9)) * 100.0, 2),
    }
    Path("reports/partC_recommender_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out

if __name__ == "__main__":
    print(run_recommender_eval())
