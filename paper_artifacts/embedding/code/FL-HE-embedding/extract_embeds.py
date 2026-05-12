import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ========== 路径 ==========
THIS_DIR = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))

FL_DATA_DIR = os.path.abspath(os.path.join(PROJ_ROOT, "..", "Data", "FLData"))
CL_VAL_CSV = os.path.abspath(os.path.join(PROJ_ROOT, "..", "Data", "CLData", "valData_cleaned.csv"))

RESULT_DIR = os.path.join(PROJ_ROOT, "results", "FL-HE")
EMBED_DIR = os.path.join(RESULT_DIR, "embeds")
os.makedirs(EMBED_DIR, exist_ok=True)

GLOBAL_ENCODER_PTH = os.path.join(RESULT_DIR, "global_encoder.pth")
SCALER_PKL = os.path.join(FL_DATA_DIR, "scaler.pkl")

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

# ========== 工具函数 ==========
def infer_feature_cols(df):
    drop_cols = set([
        "id", "ID",
        "label", "Label", "y", "target", "outcomeType",
        "lengthofStay", "stayType"
    ])
    cols = []
    for c in df.columns:
        if c in drop_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    if len(cols) == 0:
        raise ValueError("No numeric feature columns found.")
    return cols

def get_id_series(df):
    if "id" in df.columns:
        return df["id"]
    if "ID" in df.columns:
        return df["ID"]
    return None

def build_feature_key_matrix(df, feat_cols, decimals=6):
    """
    把特征四舍五入后转成 tuple key
    """
    X = df[feat_cols].values.astype(np.float32)
    Xr = np.round(X, decimals=decimals)
    keys = [tuple(row.tolist()) for row in Xr]
    return keys

def main():
    t0 = time.time()

    # ===== 1) 读 CL val =====
    cl_val_df = pd.read_csv(CL_VAL_CSV)
    cl_id_series = get_id_series(cl_val_df)

    # ===== 2) 推断特征列 =====
    cl_feat_cols = infer_feature_cols(cl_val_df)

    # ===== 3) 读第一个客户端推 in_dim 并建 encoder =====
    first_df = pd.read_csv(os.path.join(FL_DATA_DIR, CLIENT_FILES[0]))
    feat_cols = infer_feature_cols(first_df)
    in_dim = len(feat_cols)

    encoder = nn.Sequential(
        nn.Linear(in_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 32)
    )
    sd = torch.load(GLOBAL_ENCODER_PTH, map_location="cpu", weights_only=True)
    encoder.load_state_dict(sd, strict=True)
    encoder.eval()

    # ===== 4) scaler =====
    scaler = None
    if os.path.exists(SCALER_PKL):
        scaler = joblib.load(SCALER_PKL)
        print("[INFO] scaler.pkl applied when extracting embeds.")
    else:
        print("[WARN] scaler.pkl not found, skip scaling.")

    # ===== 5) 构造全局 val 标记 =====
    use_id_align = cl_id_series is not None
    if use_id_align:
        val_id_set = set(cl_id_series.astype(str).tolist())
        print(f"[INFO] Use id alignment. Global val ids: {len(val_id_set)}")
    else:
        # 用特征匹配对齐
        cl_val_keys = set(build_feature_key_matrix(cl_val_df, cl_feat_cols, decimals=6))
        print(f"[INFO] Use feature alignment. Global val keys: {len(cl_val_keys)}")

    total_train = 0
    total_val = 0

    # ===== 6) 各客户端划分并提 embedding =====
    for i, fn in enumerate(CLIENT_FILES, start=1):
        p = os.path.join(FL_DATA_DIR, fn)
        df = pd.read_csv(p)

        if use_id_align:
            ids_series = get_id_series(df)
            if ids_series is None:
                raise ValueError(f"{fn} has no id/ID, cannot use id alignment.")
            ids_str = ids_series.astype(str)
            val_mask = ids_str.isin(val_id_set)
        else:
            # 特征匹配对齐
            # 注意：我们用 feat_cols（来自 FL 客户端）做匹配
            # 若 CL 和 FL 特征名完全一致，这里也一致
            df_keys = build_feature_key_matrix(df, feat_cols, decimals=6)
            val_mask = pd.Series([k in cl_val_keys for k in df_keys], index=df.index)

        val_df = df[val_mask].copy()
        train_df = df[~val_mask].copy()

        # 如果完全匹配不到 val，退回 80/20，避免空集合导致后续崩溃
        if len(val_df) == 0:
            print(f"[WARN] {fn} matched 0 val samples, fallback to random 80/20 split.")
            df_shuf = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
            cut = int(0.8 * len(df_shuf))
            train_df = df_shuf.iloc[:cut].copy()
            val_df = df_shuf.iloc[cut:].copy()

        X_train = train_df[feat_cols].values.astype(np.float32)
        X_val = val_df[feat_cols].values.astype(np.float32)

        if scaler is not None:
            X_train = scaler.transform(X_train)
            X_val = scaler.transform(X_val)

        with torch.no_grad():
            emb_train = encoder(torch.from_numpy(X_train)).numpy()
            emb_val = encoder(torch.from_numpy(X_val)).numpy()

        # 保存 val 的 id（如果没有 id，就生成顺序号）
        ids_val_series = get_id_series(val_df)
        if ids_val_series is not None:
            ids_val = ids_val_series.values
        else:
            ids_val = np.arange(len(val_df))

        np.save(os.path.join(EMBED_DIR, f"client_{i}_base.npy"), emb_train)
        np.save(os.path.join(EMBED_DIR, f"client_{i}_test.npy"), emb_val)
        np.save(os.path.join(EMBED_DIR, f"client_{i}_test_ids.npy"), ids_val)

        total_train += len(train_df)
        total_val += len(val_df)

        print(f"[Client {i}] train={len(train_df)} val={len(val_df)} "
              f"base={emb_train.shape} test={emb_val.shape}")

    t1 = time.time()
    print(f"[INFO] Total train={total_train}, total val={total_val}")
    print(f"[Saved] embeds -> {EMBED_DIR}")
    print(f"[Time] total={t1-t0:.4f}s")

if __name__ == "__main__":
    main()
