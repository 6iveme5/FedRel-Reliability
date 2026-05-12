# -*- coding: utf-8 -*-
"""
compare_all_rhh_keys.py

放置位置：
    CHUC/densityMeasure/CL_RHH/

功能：
- 自动寻找 CL-RHH: reliability_rhh_cl.csv
- 自动寻找 FL-RHH: RHH_GLOBAL_TEST_SCORES_b*.npz
- 自动对比 FL 的全部 key：
      s_kernel_global
      s_knn_global
      s_nn_global
      s_count_global
      s_count_adapt_global
- 输出 Spearman / Pearson / MAE / R²（全部结果在一张表中）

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

# FL key 列表（自动循环）
ALL_KEYS = [
    "s_kernel_global",
    "s_knn_global",
    "s_nn_global",
    "s_count_global",
    "s_count_adapt_global"
]

DO_FLIP = False  # 是否对 FL 分数取反（通常用 False）


# 输出表
OUT_CSV = CURRENT_DIR / "rhh_fl_cl_all_keys_metrics.csv"


# ===================== 工具函数 =====================

def find_cl_rhh_csv():
    """在 densityMeasure 根目录递归寻找 CL-RHH 输出"""
    candidates = list(DM_ROOT.rglob("reliability_rhh_cl.csv"))
    if not candidates:
        raise FileNotFoundError("未找到 CL-RHH 的 reliability_rhh_cl.csv，请确认 compute_rhh_cl.py 已执行。")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    p = candidates[0]
    print(f"[INFO] 找到 CL-RHH 文件: {p}")
    return p


def find_fl_rhh_npz():
    """找到 FL-RHH npz 文件"""
    candidates = list(DM_ROOT.rglob("RHH_GLOBAL_TEST_SCORES_b*.npz"))
    if not candidates:
        raise FileNotFoundError("未找到 FL-RHH npz 文件，请确认 FL_RHH 已经运行。")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    p = candidates[0]
    print(f"[INFO] 找到 FL-RHH npz 文件: {p}")
    return p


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
    # 读取 CL-RHH
    cl_path = find_cl_rhh_csv()
    cl_df = pd.read_csv(cl_path)
    if "rhh_reliability_cl" not in cl_df.columns:
        raise KeyError(f"CL-RHH 文件缺少 rhh_reliability_cl 列：{cl_path}")
    rhh_cl = cl_df["rhh_reliability_cl"].values.astype(float)
    print(f"[INFO] CL-RHH 样本 = {len(rhh_cl)}")

    # 读取 FL-RHH npz
    fl_npz_path = find_fl_rhh_npz()
    z = np.load(fl_npz_path, allow_pickle=True)
    available_keys = list(z.files)
    print(f"[INFO] FL-RHH 可用 key: {available_keys}")

    # 保存各项结果
    rows = []

    for KEY in ALL_KEYS:
        print(f"\n[INFO] ===== 处理 key: {KEY} =====")

        if KEY not in available_keys:
            print(f"[WARNING] 跳过（文件中没有该 key）: {KEY}")
            continue

        rhh_fl = z[KEY].astype(float)
        if DO_FLIP:
            rhh_fl = -rhh_fl

        # 对齐长度
        n = min(len(rhh_cl), len(rhh_fl))
        c = rhh_cl[:n]
        f = rhh_fl[:n]
        print(f"  样本数 = {n}")

        # 计算指标
        sp, pe, mae, r2 = compute_metrics(c, f)
        print(f"  Spearman = {sp:.4f}")
        print(f"  Pearson  = {pe:.4f}")
        print(f"  MAE      = {mae:.4f}")
        print(f"  R²       = {r2:.4f}")

        rows.append({
            "FL_key": KEY,
            "Spearman": sp,
            "Pearson": pe,
            "MAE": mae,
            "R2": r2,
            "samples": n,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print("\n======================================")
    print("[INFO] 所有 FL-RHH key 的对比结果如下：")
    print(df)
    print(f"\n[INFO] 已保存到: {OUT_CSV}")
    print("======================================")


if __name__ == "__main__":
    main()
