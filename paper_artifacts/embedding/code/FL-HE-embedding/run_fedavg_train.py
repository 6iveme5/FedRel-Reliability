import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ========== 路径 ==========
THIS_DIR = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
DATA_DIR = os.path.abspath(os.path.join(PROJ_ROOT, "..", "Data", "FLData"))

RESULT_DIR = os.path.join(PROJ_ROOT, "results", "FL-HE")
os.makedirs(RESULT_DIR, exist_ok=True)

OUT_GLOBAL_MODEL = os.path.join(RESULT_DIR, "global_encoder.pth")
OUT_SERVER_LOG = os.path.join(RESULT_DIR, "train_log.txt")

SCALER_PKL = os.path.join(DATA_DIR, "scaler.pkl")

# ========== 超参 ==========
NUM_ROUNDS = 3
LOCAL_EPOCHS = 3
BATCH_SIZE = 64
LR = 1e-3
HIDDEN_DIM = 64
EMB_DIM = 32

# FedProx 正则强度
MU = 1e-2

# 你的 8 个客户端文件名
CLIENT_FILES = [
    "1ª_SÃO_JOSÉ_DE_MIPIBU.csv",
    "2ª_MOSSORÓ.csv",
    "3ª_JOÃO_CAMARA.csv",
    "4ª_CAICÓ.csv",
    "5ª_SANTA_CRUZ.csv",
    "6ª_PAU_DOS_FERROS.csv",
    "7ª_METROPOLITANA.csv",
    "8ª_AÇU.csv",
]

# ========== 模型 ==========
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
    drop_cols = set([
        "id", "ID", "label", "Label", "y", "target",
        "lengthofStay", "stayType"
    ])
    label_candidates = ["outcomeType", "label", "y", "target", "outcome"]
    label_col = None
    for c in label_candidates:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise ValueError("No label column found. Please check your CSV.")

    feat_cols = []
    for c in df.columns:
        if c == label_col or c in drop_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feat_cols.append(c)
    if len(feat_cols) == 0:
        raise ValueError("No numeric feature columns found.")
    return feat_cols, label_col

def load_client_df(path):
    df = pd.read_csv(path)
    feat_cols, label_col = infer_cols(df)
    X = df[feat_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.float32)
    if y.max() > 1:
        y = (y > 0).astype(np.float32)
    return df, X, y, feat_cols, label_col

def get_dataloader(X, y):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

def average_state_dicts(state_dicts, weights):
    new_sd = {}
    keys = state_dicts[0].keys()
    total_w = float(sum(weights))
    for k in keys:
        new_sd[k] = sum(sd[k] * (w / total_w) for sd, w in zip(state_dicts, weights))
    return new_sd

def main():
    t0 = time.time()

    # 读所有客户端
    client_data = []
    feat_cols_global = None

    for fn in CLIENT_FILES:
        p = os.path.join(DATA_DIR, fn)
        df, X, y, feat_cols, label_col = load_client_df(p)
        if feat_cols_global is None:
            feat_cols_global = feat_cols
        client_data.append((fn, df, X, y))

    # scaler（如果有）
    if os.path.exists(SCALER_PKL):
        scaler = joblib.load(SCALER_PKL)
        client_data = [
            (fn, df, scaler.transform(X), y)
            for (fn, df, X, y) in client_data
        ]
        print("[INFO] scaler.pkl applied for FL training.")
    else:
        print("[WARN] scaler.pkl not found, skip scaling.")

    in_dim = client_data[0][2].shape[1]
    global_model = MLPEncoderClassifier(in_dim, HIDDEN_DIM, EMB_DIM)

    loss_fn = nn.BCEWithLogitsLoss()

    log_lines = []
    log_lines.append(
        f"in_dim={in_dim}, rounds={NUM_ROUNDS}, local_epochs={LOCAL_EPOCHS}, mu={MU}\n"
    )

    # FedAvg + FedProx 训练
    for r in range(1, NUM_ROUNDS + 1):
        local_sds = []
        local_sizes = []
        round_loss = []

        # ===== FedProx: 保留当前全局参数 =====
        global_sd = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

        for (fn, df, X, y) in client_data:
            local_model = MLPEncoderClassifier(in_dim, HIDDEN_DIM, EMB_DIM)
            local_model.load_state_dict(global_model.state_dict())
            local_model.train()

            opt = torch.optim.Adam(local_model.parameters(), lr=LR)
            loader = get_dataloader(X, y)

            for _ in range(LOCAL_EPOCHS):
                for xb, yb in loader:
                    opt.zero_grad()
                    logit, _ = local_model(xb)
                    loss_task = loss_fn(logit, yb)

                    # ===== FedProx 正则项 =====
                    prox = 0.0
                    for name, w in local_model.state_dict().items():
                        prox += ((w - global_sd[name]) ** 2).sum()

                    loss = loss_task + MU * prox
                    loss.backward()
                    opt.step()

                    # 记录任务损失（不包含 prox）
                    round_loss.append(loss_task.item())

            local_sds.append({k: v.detach().clone() for k, v in local_model.state_dict().items()})
            local_sizes.append(len(X))

        # 聚合
        new_sd = average_state_dicts(local_sds, local_sizes)
        global_model.load_state_dict(new_sd)

        avg_loss = float(np.mean(round_loss)) if len(round_loss) > 0 else 0.0
        msg = f"[Round {r}] avg_local_loss={avg_loss:.6f}"
        print(msg)
        log_lines.append(msg + "\n")

    # 保存全局 encoder（只保存 encoder 部分）
    torch.save(global_model.encoder.state_dict(), OUT_GLOBAL_MODEL)

    t1 = time.time()
    log_lines.append(f"total_time_sec={t1-t0:.4f}\n")
    with open(OUT_SERVER_LOG, "w", encoding="utf-8") as f:
        f.writelines(log_lines)

    print(f"[Saved] global encoder -> {OUT_GLOBAL_MODEL}")
    print(f"[Saved] train log -> {OUT_SERVER_LOG}")
    print(f"[Time] total={t1-t0:.4f}s")

if __name__ == "__main__":
    main()
