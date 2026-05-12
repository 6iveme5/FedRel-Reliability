import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score

# ========= 路径 =========
THIS_DIR = os.path.dirname(__file__)
PROJ_ROOT = os.path.abspath(os.path.join(THIS_DIR))

CL_CSV = os.path.join(PROJ_ROOT, "results", "CL", "cl_embedding_reliability.csv")
FL_CSV = os.path.join(PROJ_ROOT, "results", "FL-HE", "fl_he_embedding_reliability.csv")
# 如果你想对比局部聚合版本，就改成下面这一行
# FL_CSV = os.path.join(PROJ_ROOT, "results", "FL-HE", "fl_local_agg_embedding_reliability.csv")

OUT_DIR = os.path.join(PROJ_ROOT, "results", "compare")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_CSV = os.path.join(OUT_DIR, "cl_vs_flhe_metrics_both.csv")

SCORE_COLS = ["reliability_meanexp", "reliability_kernel"]

def main():
    cl_df = pd.read_csv(CL_CSV)
    fl_df = pd.read_csv(FL_CSV)

    # 统一 id 成 str，避免类型对不上
    cl_df["id"] = cl_df["id"].astype(str)
    fl_df["id"] = fl_df["id"].astype(str)

    merged = cl_df.merge(fl_df, on="id", suffixes=("_cl", "_fl"))
    aligned_n = len(merged)

    if aligned_n == 0:
        raise ValueError("No aligned samples. Please check id columns.")

    rows = []
    print("===== CL vs FL-HE Embedding Reliability (Both scores) =====")
    print(f"aligned_n : {aligned_n}")

    for col in SCORE_COLS:
        col_cl = f"{col}_cl"
        col_fl = f"{col}_fl"

        x = merged[col_cl].values
        y = merged[col_fl].values

        sp, _ = spearmanr(x, y)
        pr, _ = pearsonr(x, y)
        mae = mean_absolute_error(x, y)
        r2 = r2_score(x, y)

        print(f"\nscore_col  : {col}")
        print(f"Spearman   : {sp:.6f}")
        print(f"Pearson    : {pr:.6f}")
        print(f"MAE        : {mae:.6f}")
        print(f"R2         : {r2:.6f}")

        rows.append({
            "score_col": col,
            "aligned_n": aligned_n,
            "Spearman": sp,
            "Pearson": pr,
            "MAE": mae,
            "R2": r2
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n[Saved] {OUT_CSV}")

if __name__ == "__main__":
    main()
