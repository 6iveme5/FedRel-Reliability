import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ========= 路径配置 =========
THIS_DIR = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))     # EmbRel-Compare/
DATA_DIR = os.path.abspath(os.path.join(PROJ_ROOT, "..", "Data", "CLData"))

TRAIN_CSV = os.path.join(DATA_DIR, "trainData_cleaned.csv")
VAL_CSV   = os.path.join(DATA_DIR, "valData_cleaned.csv")
SCALER_PKL = os.path.join(DATA_DIR, "scaler.pkl")

OUT_DIR = os.path.join(PROJ_ROOT, "results", "CL")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_ENCODER_PTH = os.path.join(OUT_DIR, "cl_encoder.pth")
OUT_LOG = os.path.join(OUT_DIR, "cl_train_log.txt")

# ========= 超参 =========
EPOCHS = 30
BATCH_SIZE = 64
LR = 1e-3
HIDDEN_DIM = 64
EMB_DIM = 32
PATIENCE = 5  # early stopping

# ========= 模型 =========
class MLPEncoderClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, emb_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim)
        )
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        logit = self.head(z).squeeze(1)
        return logit, z

def infer_cols(df):
    drop_cols = set(["id", "ID", "label", "Label", "y", "target",
                     "lengthofStay", "stayType"])
    label_candidates = ["outcomeType", "label", "y", "target", "outcome"]
    label_col = None
    for c in label_candidates:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise ValueError("No label column found in CLData.")

    feat_cols = []
    for c in df.columns:
        if c == label_col or c in drop_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feat_cols.append(c)
    if len(feat_cols) == 0:
        raise ValueError("No numeric feature columns found.")
    return feat_cols, label_col

def make_loader(X, y, shuffle=True):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=False)

def eval_loss(model, loader, loss_fn):
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb in loader:
            logit, _ = model(xb)
            loss = loss_fn(logit, yb)
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0

def main():
    t0 = time.time()

    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)

    feat_cols, label_col = infer_cols(train_df)

    X_train = train_df[feat_cols].values.astype(np.float32)
    y_train = train_df[label_col].values.astype(np.float32)
    X_val   = val_df[feat_cols].values.astype(np.float32)
    y_val   = val_df[label_col].values.astype(np.float32)

    if y_train.max() > 1:
        y_train = (y_train > 0).astype(np.float32)
    if y_val.max() > 1:
        y_val = (y_val > 0).astype(np.float32)

    # scaler
    if os.path.exists(SCALER_PKL):
        scaler = joblib.load(SCALER_PKL)
        X_train = scaler.transform(X_train)
        X_val = scaler.transform(X_val)
        print("[INFO] scaler.pkl applied.")
    else:
        print("[WARN] scaler.pkl not found, skip scaling.")

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader   = make_loader(X_val, y_val, shuffle=False)

    model = MLPEncoderClassifier(in_dim=X_train.shape[1],
                                 hidden_dim=HIDDEN_DIM,
                                 emb_dim=EMB_DIM)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best_val = 1e9
    bad_epochs = 0
    log_lines = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        ep_losses = []

        for xb, yb in train_loader:
            opt.zero_grad()
            logit, _ = model(xb)
            loss = loss_fn(logit, yb)
            loss.backward()
            opt.step()
            ep_losses.append(loss.item())

        train_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        val_loss = eval_loss(model, val_loader, loss_fn)

        msg = f"[Epoch {ep}] train_loss={train_loss:.6f} val_loss={val_loss:.6f}"
        print(msg)
        log_lines.append(msg + "\n")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            bad_epochs = 0
            # 保存最佳 encoder
            torch.save(model.encoder.state_dict(), OUT_ENCODER_PTH)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("[INFO] Early stopping.")
                break

    t1 = time.time()
    log_lines.append(f"best_val_loss={best_val:.6f}\n")
    log_lines.append(f"total_time_sec={t1-t0:.4f}\n")
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.writelines(log_lines)

    print(f"[Saved] best encoder -> {OUT_ENCODER_PTH}")
    print(f"[Saved] train log -> {OUT_LOG}")
    print(f"[Time] total={t1-t0:.4f}s")

if __name__ == "__main__":
    main()
