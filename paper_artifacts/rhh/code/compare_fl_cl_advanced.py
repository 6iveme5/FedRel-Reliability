# -*- coding: utf-8 -*-
"""
compare_fl_cl_advanced.py

放置位置：
    CHUC/densityMeasure/CL_RHH/

功能：
- 读取 FL 高级 RHH 分数: FL_RHH/RHH_Hashes/RHH_GLOBAL_TEST_SCORES_b{BITS}.npz
- 读取 CL 高级 RHH 分数: CL_RHH/results/RHH_GLOBAL_TEST_SCORES_CL_b{BITS}.npz
- 对它们共同拥有的 key 逐一比较：
    Spearman / Pearson / MAE / R²
- 输出到 rhh_fl_cl_advanced_metrics.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score

# ===================== 配置 =====================

# 当前脚本目录：CHUC/densityMeasure/CL_RHH
CURRENT_DIR = Path(__file__).resolve().parents[0]

# densityMeasure 根目录：CHUC/densityMeasure
DM_ROOT = CURRENT_DIR.parents[0]

BITS = 256  # 要和你 FL/CL npz 中的一致

# 路径
FL_NPZ = DM_ROOT / "FL_RHH" / "RHH_Hashes" / f"RHH_GLOBAL_TEST_SCORES_b{BITS}.npz"
CL_NPZ = CURRENT_DIR / "results" / f"RHH_GLOBAL_TEST_SCORES_CL_b{BITS}.npz"

OUT_CSV = CURRENT_DIR / "rhh_fl_cl_advanced_metrics.csv"


# ===================== 工具函数 =====================

def compute_metrics(ref, pred):
    """计算 Spearman / Pearson / MAE / R²"""
    ref = np.asarray(ref).reshape(-1)
    pred = np.asarray(pred).reshape(-1)
    mask = ~np.isnan(ref) & ~np.isnan(pred)
    ref = ref[mask]
    pred = pred[mask]

    sp, _ = spearmanr(ref, pred)
    pe, _ = pearsonr(ref, pred)
    mae = mean_absolute_error(ref, pred)
    r2 = r2_score(ref, pred)
    return sp, pe, mae, r2


# ===================== 主流程 =====================

def main():
    if not FL_NPZ.exists():
        raise FileNotFoundError(f"未找到 FL npz: {FL_NPZ}")
    if not CL_NPZ.exists():
        raise FileNotFoundError(f"未找到 CL npz: {CL_NPZ}")

    print(f"[INFO] 读取 FL npz: {FL_NPZ}")
    z_fl = np.load(FL_NPZ, allow_pickle=True)

    print(f"[INFO] 读取 CL npz: {CL_NPZ}")
    z_cl = np.load(CL_NPZ, allow_pickle=True)

    keys_fl = set(z_fl.files)
    keys_cl = set(z_cl.files)

    # 排除一些元数据，只保留真正的分数 key
    meta_keys = {"weights", "bits", "radius_r", "m", "nbytes",
                 "k_neighbors", "sigma", "n_train", "n_test"}
    common_keys = sorted((keys_fl & keys_cl) - meta_keys)

    print(f"[INFO] FL keys: {sorted(keys_fl)}")
    print(f"[INFO] CL keys: {sorted(keys_cl)}")
    print(f"[INFO] 共同的 score key 有: {common_keys}")

    rows = []

    for key in common_keys:
        print(f"\n[INFO] 对比 key: {key}")

        v_fl = z_fl[key].astype(float)
        v_cl = z_cl[key].astype(float)

        # 对齐长度
        n = min(len(v_fl), len(v_cl))
        v_fl = v_fl[:n]
        v_cl = v_cl[:n]
        print(f"  样本数 = {n}")

        sp, pe, mae, r2 = compute_metrics(v_cl, v_fl)

        print(f"  Spearman = {sp:.4f}")
        print(f"  Pearson  = {pe:.4f}")
        print(f"  MAE      = {mae:.4f}")
        print(f"  R²       = {r2:.4f}")

        rows.append({
            "key": key,
            "Spearman": sp,
            "Pearson": pe,
            "MAE": mae,
            "R2": r2,
            "n_samples": n,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print("\n[INFO] 所有 key 的对比结果：")
    print(df)
    print(f"\n[INFO] 已保存到: {OUT_CSV}")


if __name__ == "__main__":
    main()
