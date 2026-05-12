# -*- coding: utf-8 -*-
"""
compare_fl_cl_advanced_with_calibration.py

放置位置：
    CHUC/densityMeasure/CL_RHH/

功能：
- 读取 FL 高级 RHH 分数: FL_RHH/RHH_Hashes/RHH_GLOBAL_TEST_SCORES_b{BITS}.npz
- 读取 CL 高级 RHH 分数: CL_RHH/results/RHH_GLOBAL_TEST_SCORES_CL_b{BITS}.npz
- 对两边共同拥有的每个 key：
    - 计算 Raw：Spearman / Pearson / MAE / R²
    - 计算 Poly 校准 (FL -> CL)：Spearman / Pearson / MAE / R²
    - 计算 Iso 校准 (FL -> CL)：Spearman / Pearson / MAE / R²
- 结果输出到 rhh_fl_cl_advanced_with_calibration.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression

# ===================== 配置 =====================

# 当前脚本目录：CHUC/densityMeasure/CL_RHH
CURRENT_DIR = Path(__file__).resolve().parents[0]

# densityMeasure 根目录：CHUC/densityMeasure
DM_ROOT = CURRENT_DIR.parents[0]

BITS = 256            # 要和 FL/CL npz 中一致
POLY_DEGREE = 3       # 多项式校准阶数

FL_NPZ = DM_ROOT / "FL_RHH" / "RHH_Hashes" / f"RHH_GLOBAL_TEST_SCORES_b{BITS}.npz"
CL_NPZ = CURRENT_DIR / "results" / f"RHH_GLOBAL_TEST_SCORES_CL_b{BITS}.npz"

OUT_CSV = CURRENT_DIR / "rhh_fl_cl_advanced_with_calibration.csv"


# ===================== 工具函数 =====================

def compute_raw_metrics(cl, fl):
    """Raw：Spearman / Pearson / MAE / R²（CL 为参考，FL 为预测）"""
    cl = np.asarray(cl).reshape(-1)
    fl = np.asarray(fl).reshape(-1)
    mask = ~np.isnan(cl) & ~np.isnan(fl)
    cl = cl[mask]
    fl = fl[mask]

    if len(np.unique(cl)) <= 1 or len(np.unique(fl)) <= 1:
        # 某一边是常数，相关系数没有意义
        sp = np.nan
        pe = np.nan
    else:
        sp, _ = spearmanr(cl, fl)
        pe, _ = pearsonr(cl, fl)

    mae = mean_absolute_error(cl, fl)
    r2 = r2_score(cl, fl)

    return sp, pe, mae, r2


def compute_poly_calibration(cl, fl, degree=3):
    """
    用多项式回归拟合：fl -> cl
    返回校准后的 MAE / R² / Spearman / Pearson
    """
    cl = np.asarray(cl).reshape(-1)
    fl = np.asarray(fl).reshape(-1)
    mask = ~np.isnan(cl) & ~np.isnan(fl)
    cl = cl[mask]
    fl = fl[mask]

    if len(np.unique(fl)) <= 1:
        # 输入常数，无法拟合
        return np.nan, np.nan, np.nan, np.nan

    X = fl.reshape(-1, 1)
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    reg = LinearRegression()
    reg.fit(X_poly, cl)
    cl_pred = reg.predict(X_poly)

    mae = mean_absolute_error(cl, cl_pred)
    r2 = r2_score(cl, cl_pred)

    if len(np.unique(cl_pred)) <= 1:
        sp = np.nan
        pe = np.nan
    else:
        sp, _ = spearmanr(cl, cl_pred)
        pe, _ = pearsonr(cl, cl_pred)

    return mae, r2, sp, pe


def compute_iso_calibration(cl, fl):
    """
    用 Isotonic 回归拟合：fl -> cl
    返回校准后的 MAE / R² / Spearman / Pearson
    """
    cl = np.asarray(cl).reshape(-1)
    fl = np.asarray(fl).reshape(-1)
    mask = ~np.isnan(cl) & ~np.isnan(fl)
    cl = cl[mask]
    fl = fl[mask]

    if len(np.unique(fl)) <= 1:
        # 输入常数，无法拟合
        return np.nan, np.nan, np.nan, np.nan

    iso = IsotonicRegression(out_of_bounds="clip")
    cl_pred = iso.fit_transform(fl, cl)

    mae = mean_absolute_error(cl, cl_pred)
    r2 = r2_score(cl, cl_pred)

    if len(np.unique(cl_pred)) <= 1:
        sp = np.nan
        pe = np.nan
    else:
        sp, _ = spearmanr(cl, cl_pred)
        pe, _ = pearsonr(cl, cl_pred)

    return mae, r2, sp, pe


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

    meta_keys = {"weights", "bits", "radius_r", "m", "nbytes",
                 "k_neighbors", "sigma", "n_train", "n_test"}
    common_keys = sorted((keys_fl & keys_cl) - meta_keys)

    print(f"[INFO] FL keys: {sorted(keys_fl)}")
    print(f"[INFO] CL keys: {sorted(keys_cl)}")
    print(f"[INFO] 共同的 score key 有: {common_keys}")

    rows = []

    for key in common_keys:
        print(f"\n[INFO] ===== 处理 key: {key} =====")

        v_fl = z_fl[key].astype(float)
        v_cl = z_cl[key].astype(float)

        n = min(len(v_fl), len(v_cl))
        v_fl = v_fl[:n]
        v_cl = v_cl[:n]
        print(f"  对齐样本数 = {n}")

        # Raw
        sp_raw, pe_raw, mae_raw, r2_raw = compute_raw_metrics(v_cl, v_fl)
        print(f"  [Raw]  Spearman={sp_raw:.4f}  Pearson={pe_raw:.4f}  MAE={mae_raw:.4f}  R²={r2_raw:.4f}")

        # Poly
        mae_poly, r2_poly, sp_poly, pe_poly = compute_poly_calibration(v_cl, v_fl, degree=POLY_DEGREE)
        print(f"  [Poly] Spearman={sp_poly:.4f}  Pearson={pe_poly:.4f}  MAE={mae_poly:.4f}  R²={r2_poly:.4f}")

        # Iso
        mae_iso, r2_iso, sp_iso, pe_iso = compute_iso_calibration(v_cl, v_fl)
        print(f"  [Iso]  Spearman={sp_iso:.4f}  Pearson={pe_iso:.4f}  MAE={mae_iso:.4f}  R²={r2_iso:.4f}")

        rows.append({
            "key": key,
            "n_samples": n,
            "raw_Spearman": sp_raw,
            "raw_Pearson": pe_raw,
            "raw_MAE": mae_raw,
            "raw_R2": r2_raw,
            "poly_degree": POLY_DEGREE,
            "poly_Spearman": sp_poly,
            "poly_Pearson": pe_poly,
            "poly_MAE": mae_poly,
            "poly_R2": r2_poly,
            "iso_Spearman": sp_iso,
            "iso_Pearson": pe_iso,
            "iso_MAE": mae_iso,
            "iso_R2": r2_iso,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print("\n[INFO] 所有 key 的 Raw/Poly/Iso 指标：")
    print(df)
    print(f"\n[INFO] 已保存到: {OUT_CSV}")


if __name__ == "__main__":
    main()
