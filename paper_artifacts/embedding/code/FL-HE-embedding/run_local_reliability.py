import os
import time
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# ========== 路径 ==========
THIS_DIR = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))

RESULT_DIR = os.path.join(PROJ_ROOT, "results", "FL-HE")
EMBED_DIR = os.path.join(RESULT_DIR, "embeds")
LOCAL_REL_DIR = os.path.join(RESULT_DIR, "local_rel")
os.makedirs(LOCAL_REL_DIR, exist_ok=True)

# ========== 超参 ==========
K = 10
SIGMA = 1.0

def l2_normalize(x, eps=1e-12):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (n + eps)

def compute_local_scores(base_emb, test_emb):
    nn_model = NearestNeighbors(n_neighbors=K, metric="euclidean")
    nn_model.fit(base_emb)
    dists, _ = nn_model.kneighbors(test_emb, return_distance=True)

    score_meanexp = np.exp(-dists).mean(axis=1)
    score_kernel = np.exp(-(dists ** 2) / (2 * SIGMA ** 2)).mean(axis=1)
    return score_meanexp, score_kernel

def main():
    t0 = time.time()
    total_test = 0

    for i in range(1, 9):
        base_path = os.path.join(EMBED_DIR, f"client_{i}_base.npy")
        test_path = os.path.join(EMBED_DIR, f"client_{i}_test.npy")
        ids_path  = os.path.join(EMBED_DIR, f"client_{i}_test_ids.npy")

        base_emb = np.load(base_path)
        test_emb = np.load(test_path)
        test_ids = np.load(ids_path, allow_pickle=True)

        # 可选：归一化（和 CL 同步）
        base_emb = l2_normalize(base_emb)
        test_emb = l2_normalize(test_emb)

        s_exp, s_ker = compute_local_scores(base_emb, test_emb)

        out_df = pd.DataFrame({
            "id": test_ids,
            "reliability_meanexp": s_exp,
            "reliability_kernel": s_ker,
            "client_id": i,
            "client_test_n": len(test_emb)
        })

        out_csv = os.path.join(LOCAL_REL_DIR, f"client_{i}_local_reliability.csv")
        out_df.to_csv(out_csv, index=False)

        total_test += len(out_df)
        print(f"[Client {i}] saved local reliability -> {out_csv}  n={len(out_df)}")

    t1 = time.time()
    print(f"[INFO] total local test samples={total_test}")
    print(f"[Time] total={t1-t0:.4f}s")

if __name__ == "__main__":
    main()
