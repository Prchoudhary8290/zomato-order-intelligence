import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.features import build_features, compute_restaurant_freq

TARGET = "delivery_time_min"
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_x_rain",
]
CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_bin",
]


class TabularETANet(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def run_neural_challenger():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_full = pd.read_csv("data/train_imputed.csv")
    test_raw = pd.read_csv("data/test_imputed.csv")

    tr_sub, val_sub = train_test_split(
        train_full,
        test_size=0.15,
        random_state=42,
        stratify=train_full["cancelled"],
    )

    freq_counts = compute_restaurant_freq(tr_sub)
    tr_fe = build_features(tr_sub, freq_counts)
    val_fe = build_features(val_sub, freq_counts)
    te_fe = build_features(test_raw, freq_counts)

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])

    X_tr = prep.fit_transform(tr_fe[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)
    X_val = prep.transform(val_fe[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)
    X_te = prep.transform(te_fe[NUMERIC_FEATURES + CATEGORICAL_FEATURES]).astype(np.float32)

    y_tr = tr_fe[TARGET].to_numpy(dtype=np.float32)
    y_val = val_fe[TARGET].to_numpy(dtype=np.float32)
    y_te = te_fe[TARGET].to_numpy(dtype=np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=128,
        shuffle=True,
    )

    model = TabularETANet(X_tr.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_state = None
    epochs = 25

    X_val_t = torch.from_numpy(X_val).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t).cpu().numpy()
        val_rmse = float(root_mean_squared_error(y_val, val_preds))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if epoch in (1, 10, 20, epochs):
            print(
                f"EPOCH={epoch:02d}/{epochs} | TRAIN_MSE={np.mean(batch_losses):.4f} | VAL_RMSE={val_rmse:.4f}",
                flush=True,
            )

    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    torch.save(best_state, "models/eta_pytorch_mlp.pt")
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    with torch.no_grad():
        test_preds = model(torch.from_numpy(X_te).to(device)).cpu().numpy()

    test_mae = float(mean_absolute_error(y_te, test_preds))
    test_rmse = float(root_mean_squared_error(y_te, test_preds))
    test_r2 = float(r2_score(y_te, test_preds))

    print(
        f"DEVICE={device} | BEST_VAL_RMSE={best_val_rmse:.4f} "
        f"| TEST_MAE={test_mae:.4f} | TEST_RMSE={test_rmse:.4f} | TEST_R2={test_r2:.4f}",
        flush=True,
    )

    log_row = pd.DataFrame([{
        "stage": "C3_neural",
        "model": f"pytorch_mlp_{device.type}",
        "val_rmse": round(best_val_rmse, 4),
        "test_mae": round(test_mae, 4),
        "test_rmse": round(test_rmse, 4),
        "test_r2": round(test_r2, 4),
    }])
    log_path = "experiments/experiment_log.csv"
    if os.path.exists(log_path):
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_row], ignore_index=True)
    else:
        combined = log_row
    combined.to_csv(log_path, index=False)


if __name__ == "__main__":
    run_neural_challenger()
