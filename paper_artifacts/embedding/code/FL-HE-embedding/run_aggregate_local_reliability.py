import os
import time
import pandas as pd
import numpy as np

# ========== 路径 ==========
THIS_DIR = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))

RESULT_DIR = os.path.join(PROJ_ROOT, "results", "FL-HE")
LOCAL_REL_DIR = os.path.join(RESULT_DIR, "local_rel")
OUT_CSV = os.path.join(RESULT_DIR, "fl_local_agg_embedding_reliability.csv")

def main():
    t0 = time.time()

    all_dfs = []
    for i in range(1, 9):
        p = os.path.join(LOCAL_REL_DIR, f"client_{i}_local_reliability.csv")
        df = pd.read_csv(p)
        all_dfs.append(df)

    df_all = pd.concat(all_dfs, axis=0, ignore_index=True)

    # 统一 id 为 str 便于 group
    df_all["id"] = df_all["id"].astype(str)

    # 权重：每个客户端的 test 样本数（同一客户端内相同）
    df_all["w"] = df_all["client_test_n"].astype(float)

    # 加权平均聚合
    def wavg(g, col):
        return np.sum(g[col] * g["w"]) / np.sum(g["w"])

    agg = df_all.groupby("id").apply(
        lambda g: pd.Series({
            "reliability_meanexp": wavg(g, "reliability_meanexp"),
            "reliability_kernel": wavg(g, "reliability_kernel"),
            "contributors": g["client_id"].nunique()
        })
    ).reset_index()

    agg.to_csv(OUT_CSV, index=False)

    t1 = time.time()
    print(f"[Saved] aggregated reliability -> {OUT_CSV}  n={len(agg)}")
    print(f"[Time] total={t1-t0:.4f}s")

if __name__ == "__main__":
    main()
