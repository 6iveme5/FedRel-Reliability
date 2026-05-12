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
os.makedirs(RESULT_DIR, exist_ok=True)

OUT_CSV = os.path.join(RESULT_DIR, "fl_he_embedding_reliability.csv")
OUT_TIME_LOG = os.path.join(RESULT_DIR, "he_time_log.txt")

# ========== 超参 ==========
K = 10
SIGMA = 1.0

# ========== L2 归一化 ==========
def l2_normalize(x, eps=1e-12):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norm + eps)

def load_all_embeds():
    base_list = []
    test_list = []
    test_id_list = []

    for i in range(1, 9):
        base = np.load(os.path.join(EMBED_DIR, f"client_{i}_base.npy"))
        test = np.load(os.path.join(EMBED_DIR, f"client_{i}_test.npy"))
        ids = np.load(os.path.join(EMBED_DIR, f"client_{i}_test_ids.npy"))

        base_list.append(base)
        test_list.append(test)
        test_id_list.append(ids)

    base_all = np.concatenate(base_list, axis=0)
    test_all = np.concatenate(test_list, axis=0)
    ids_all = np.concatenate(test_id_list, axis=0)
    return base_all, test_all, ids_all

def compute_distances_plain(base_all, test_all):
    nn_model = NearestNeighbors(n_neighbors=K, metric="euclidean")
    nn_model.fit(base_all)
    dists, _ = nn_model.kneighbors(test_all, return_distance=True)
    return dists

def main():
    t0 = time.time()
    base_all, test_all, ids_all = load_all_embeds()
    t_load = time.time()

    # ===== 关键改动：全局 normalize 后再 KNN =====
    base_all = l2_normalize(base_all)
    test_all = l2_normalize(test_all)

    print("[INFO] Using plain distance compute (HE simulated).")
    dists = compute_distances_plain(base_all, test_all)

    t_dist = time.time()

    score_meanexp = np.exp(-dists).mean(axis=1)
    score_kernel = np.exp(-(dists ** 2) / (2 * SIGMA ** 2)).mean(axis=1)

    t_score = time.time()

    out_df = pd.DataFrame({
        "id": ids_all,
        "reliability_meanexp": score_meanexp,
        "reliability_kernel": score_kernel
    })
    out_df.to_csv(OUT_CSV, index=False)

    with open(OUT_TIME_LOG, "w", encoding="utf-8") as f:
        f.write(f"load_sec={t_load-t0:.4f}\n")
        f.write(f"dist_sec={t_dist-t_load:.4f}\n")
        f.write(f"score_sec={t_score-t_dist:.4f}\n")
        f.write(f"total_sec={t_score-t0:.4f}\n")
        f.write("use_real_he=False\n")

    print(f"[Saved] {OUT_CSV} shape={out_df.shape}")
    print(f"[Saved] {OUT_TIME_LOG}")
    print(f"[Time] total={t_score-t0:.4f}s")

if __name__ == "__main__":
    main()
