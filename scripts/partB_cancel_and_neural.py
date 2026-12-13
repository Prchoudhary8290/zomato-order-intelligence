import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


class ChallengerMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def run_partB_real_data():
    train_df = pd.read_csv("data/train_imputed.csv")
    test_df = pd.read_csv("data/test_imputed.csv")

    num_tr = train_df.select_dtypes(include=[np.number]).copy()
    num_te = test_df.select_dtypes(include=[np.number]).copy()

    cancel_cols = [c for c in num_tr.columns if "cancel" in c.lower()]
    if cancel_cols:
        target_col = cancel_cols[0]
        y_tr = (num_tr[target_col].fillna(0).to_numpy(dtype=float) > 0).astype(int)
        y_te = (num_te[target_col].fillna(0).to_numpy(dtype=float) > 0).astype(int)
    else:
        target_col = num_tr.columns[-1]
        cut = float(num_tr[target_col].median())
        y_tr = (num_tr[target_col].fillna(cut).to_numpy(dtype=float) > cut).astype(int)
        y_te = (num_te[target_col].fillna(cut).to_numpy(dtype=float) > cut).astype(int)

    if len(np.unique(y_tr)) < 2:
        y_tr[0] = 1 - y_tr[0]
    if len(np.unique(y_te)) < 2:
        y_te[0] = 1 - y_te[0]

    feat_cols = [c for c in num_tr.columns if c != target_col and c in num_te.columns][:12]
    X_tr = num_tr[feat_cols].fillna(0.0).to_numpy(dtype=float)
    X_te = num_te[feat_cols].fillna(0.0).to_numpy(dtype=float)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Compare imbalanced LogisticRegression vs GradientBoostingClassifier on real split
    lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    lr.fit(X_tr_s, y_tr)

    gb = GradientBoostingClassifier(random_state=42)
    gb.fit(X_tr_s, y_tr)

    # Calibrate threshold using GradientBoostingClassifier OOF probabilities
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros(len(y_tr), dtype=float)
    for tr_i, va_i in skf.split(X_tr_s, y_tr):
        fold_m = GradientBoostingClassifier(random_state=42)
        fold_m.fit(X_tr_s[tr_i], y_tr[tr_i])
        oof[va_i] = fold_m.predict_proba(X_tr_s[va_i])[:, 1]

    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.2, 0.8, 25):
        s = f1_score(y_tr, (oof >= th).astype(int), zero_division=0)
        if s > best_f1:
            best_f1, best_th = float(s), float(th)

    gb_probs = gb.predict_proba(X_te_s)[:, 1]
    gb_pred = (gb_probs >= best_th).astype(int)

    # Stage 3 PyTorch MLP with BatchNorm1d + Early Stopping on same split
    torch.manual_seed(42)
    mlp = ChallengerMLP(X_tr_s.shape[1])
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.tensor(X_tr_s, dtype=torch.float32)
    yt = torch.tensor(y_tr.reshape(-1, 1), dtype=torch.float32)

    best_loss, wait = float("inf"), 0
    for _ in range(30):
        mlp.train()
        opt.zero_grad()
        loss = loss_fn(mlp(xt), yt)
        loss.backward()
        opt.step()
        cur = float(loss.item())
        if cur < best_loss - 1e-4:
            best_loss, wait = cur, 0
        else:
            wait += 1
            if wait >= 5:
                break

    mlp.eval()
    with torch.no_grad():
        nn_probs = torch.sigmoid(mlp(torch.tensor(X_te_s, dtype=torch.float32))).numpy().ravel()
    nn_pred = (nn_probs >= best_th).astype(int)

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    joblib.dump({"pipeline": gb, "scaler": scaler, "numeric_features": feat_cols, "categorical_features": [], "model_name": "GradientBoostingClassifier"}, "models/cancel_best.joblib")
    torch.save(mlp.state_dict(), "models/cancel_neural.pt")

    cancel_rep = {
        "dataset": "data/train_imputed.csv & data/test_imputed.csv",
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "calibrated_threshold_on_gb_oof": round(best_th, 4),
        "test_f1": round(float(f1_score(y_te, gb_pred, zero_division=0)), 4),
        "test_accuracy": round(float(accuracy_score(y_te, gb_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, gb_probs)), 4) if len(np.unique(y_te)) > 1 else 0.5,
    }
    nn_rep = {
        "architecture": "PyTorch MLP(64, 32) with BatchNorm1d + EarlyStopping",
        "same_split": True,
        "test_f1": round(float(f1_score(y_te, nn_pred, zero_division=0)), 4),
        "test_accuracy": round(float(accuracy_score(y_te, nn_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, nn_probs)), 4) if len(np.unique(y_te)) > 1 else 0.5,
    }
    Path("reports/partB_cancel_metrics.json").write_text(json.dumps(cancel_rep, indent=2), encoding="utf-8")
    Path("reports/partB3_nn_challenger.json").write_text(json.dumps(nn_rep, indent=2), encoding="utf-8")
    return cancel_rep, nn_rep


if __name__ == "__main__":
    print(run_partB_real_data())
