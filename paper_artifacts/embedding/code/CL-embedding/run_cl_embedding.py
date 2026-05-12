import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors

# ========= 路径配置 =========
THIS_DIR = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
DATA_DIR = os.path.abspath(os.path.join(PROJ_ROOT, "..", "Data", "CLData"))

TRAIN_CSV = os.path.join(DATA_DIR, "trainData_cleaned.csv")
TEST_CSV  = os.path.join(DATA_DIR, "valData_cleaned.csv")
SCALER_PKL = os.path.join(DATA_DIR, "scaler.pkl")

OUT_DIR = os.path.join(PROJ_ROOT, "results", "CL")
os.makedirs(OUT_DIR, exist_ok=True)

ENCODER_PTH = os.path.join(OUT_DIR, "cl_encoder.pth")
OUT_CSV = os.path.join(OUT_DIR, "cl_embedding_reliability.csv")

# ========= 超参 =========
K = 10
SIGMA = 1.0

def l2_normalize(x, eps=1e-12):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (n + eps)

def infer_feature_cols(df):
    drop_cols = set([
        "id", "ID",
        "label", "Label",
        "outcomeType", "lengthofStay", "stayType",
        "y", "target"
    ])
    cols = []
    for c in df.columns:
        if c in drop_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols

def main():
    t0 = time.time()

    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    feat_cols = infer_feature_cols(train_df)
    X_train = train_df[feat_cols].values.astype(np.float32)
    X_test  = test_df[feat_cols].values.astype(np.float32)

    if os.path.exists(SCALER_PKL):
        scaler = joblib.load(SCALER_PKL)
        X_train = scaler.transform(X_train)
        X_test  = scaler.transform(X_test)
        print("[INFO] scaler.pkl applied.")
    else:
        print("[WARN] scaler.pkl not found, skip scaling.")

    in_dim = X_train.shape[1]
    encoder = nn.Sequential(
        nn.Linear(in_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 32)
    )

    sd = torch.load(ENCODER_PTH, map_location="cpu", weights_only=True)
    encoder.load_state_dict(sd, strict=True)
    encoder.eval()

    with torch.no_grad():
        emb_train = encoder(torch.from_numpy(X_train)).numpy()
        emb_test  = encoder(torch.from_numpy(X_test)).numpy()

    emb_train = l2_normalize(emb_train)
    emb_test  = l2_normalize(emb_test)

    t_embed = time.time()

    nn_model = NearestNeighbors(n_neighbors=K, metric="euclidean")
    nn_model.fit(emb_train)
    dists, _ = nn_model.kneighbors(emb_test, return_distance=True)

    score_meanexp = np.exp(-dists).mean(axis=1)
    score_kernel = np.exp(-(dists**2) / (2 * SIGMA**2)).mean(axis=1)

    if "id" in test_df.columns:
        ids = test_df["id"].values
    elif "ID" in test_df.columns:
        ids = test_df["ID"].values
    else:
        ids = np.arange(len(test_df))

    out_df = pd.DataFrame({
        "id": ids,
        "reliability_meanexp": score_meanexp,
        "reliability_kernel": score_kernel
    })
    out_df.to_csv(OUT_CSV, index=False)

    t1 = time.time()
    print(f"[Saved] {OUT_CSV} shape={out_df.shape}")
    print(f"[Time] total={t1-t0:.4f}s embed={t_embed-t0:.4f}s knn={t1-t_embed:.4f}s")

if __name__ == "__main__":
    main()
