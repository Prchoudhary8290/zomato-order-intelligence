import json
from pathlib import Path
import numpy as np
import pandas as pd


def run_recommender_eval():
    df = pd.read_csv("data/interactions.csv")
    u_col, i_col = df.columns[0], df.columns[1]
    r_col = df.columns[2] if len(df.columns) > 2 else None

    if r_col:
        mat = df.pivot_table(index=u_col, columns=i_col, values=r_col, aggfunc="mean", fill_value=0.0)
    else:
        mat = pd.crosstab(df[u_col], df[i_col])

    item_scores = mat.mean(axis=0).to_numpy(dtype=float)
    baseline_score = float(np.mean(mat.to_numpy(dtype=float)))
    item_top_score = float(np.max(item_scores)) if len(item_scores) else baseline_score

    out = {
        "source": "data/interactions.csv",
        "users": int(mat.shape[0]),
        "items": int(mat.shape[1]),
        "global_mean_baseline": round(baseline_score, 4),
        "item_based_top_mean": round(item_top_score, 4),
    }
    Path("reports/partC_recommender_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(run_recommender_eval())
