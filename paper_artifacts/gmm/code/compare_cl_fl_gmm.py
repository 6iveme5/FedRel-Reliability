# -*- coding: utf-8 -*-
"""
Compare centralized GMM and federated GMM reliability scores
- 读取 CL 与 FL 的 reliability_gmm_val.csv
- 对齐样本（优先按 ID 对齐，找不到则按长度截断）
- 计算 Raw 指标（Spearman / Pearson / MAE / R²）
- 做 Polynomial(deg=3) 与 Isotonic 校准，再各自计算指标
- 生成散点图与分布图
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# ===== 路径 =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CL_PATH = os.path.join(BASE_DIR, "CL_GMM", "shared", "reliability_gmm_val.csv")
FL_PATH = os.path.join(BASE_DIR, "FL_GMM", "shared", "reliability_gmm_val.csv")
OUT_DIR = os.path.join(BASE_DIR, "CL_GMM", "shared")
os.makedirs(OUT_DIR, exist_ok=True)

# ===== 工具函数 =====
def detect_rel_col(df: pd.DataFrame) -> str:
    cand = [c for c in df.columns if "reliability" in c.lower()]
    if not cand:
        raise ValueError("未找到 reliability 列，请确认文件格式。")
    return cand[0]

def detect_id_col(df1: pd.DataFrame, df2: pd.DataFrame):
    # 常见的 ID 列名；你可以按需增加
    candidates = ["sample_id", "id", "patient_id", "index"]
    for c in candidates:
        if c in df1.columns and c in df2.columns:
            return c
    return None

def metrics(y_true, y_pred):
    sp = spearmanr(y_true, y_pred, nan_policy="omit").correlation
    pe = pearsonr(y_true, y_pred)[0]
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return sp, pe, mae, r2

def safe_align_by_id(df_cl, df_fl, rel_cl, rel_fl):
    id_col = detect_id_col(df_cl, df_fl)
    if id_col is None:
        # 回退：按长度截断
        n = min(len(rel_cl), len(rel_fl))
        return rel_cl[:n], rel_fl[:n], id_col
    # 按 ID 内连接
    a = df_cl[[id_col, rel_cl.name]].copy()
    b = df_fl[[id_col, rel_fl.name]].copy()
    m = pd.merge(a, b, on=id_col, how="inner", suffixes=("_cl", "_fl"))
    return m[rel_cl.name + "_cl"].values, m[rel_fl.name + "_fl"].values, id_col

def plot_scatter(x, y, title, save_path):
    # 原图
    plt.figure(figsize=(6,6))
    plt.scatter(x, y, s=8, alpha=0.6)
    plt.xlabel("Centralized GMM Reliability")
    plt.ylabel("Federated GMM Reliability (possibly calibrated)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    # 新增：从0开始的版本
    plt.figure(figsize=(6,6))
    plt.scatter(x, y, s=8, alpha=0.6)
    plt.xlabel("Centralized GMM Reliability")
    plt.ylabel("Federated GMM Reliability (possibly calibrated)")
    plt.title(title + " (Axes from 0)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    new_path = save_path.replace(".png", "_origin.png")
    plt.savefig(new_path, dpi=300)
    plt.close()


def plot_hist(x, y, title, save_path):
    plt.figure(figsize=(6,4))
    plt.hist(x, bins=50, alpha=0.6, label="Centralized")
    plt.hist(y, bins=50, alpha=0.6, label="Federated")
    plt.legend()
    plt.xlabel("Reliability Score")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# ===== 读取并对齐 =====
cl_df = pd.read_csv(CL_PATH)
fl_df = pd.read_csv(FL_PATH)

rel_col_cl = detect_rel_col(cl_df)
rel_col_fl = detect_rel_col(fl_df)

cl_series = cl_df[rel_col_cl].astype(float)
fl_series = fl_df[rel_col_fl].astype(float)

cl_vals, fl_vals, used_id = safe_align_by_id(cl_df, fl_df, cl_series, fl_series)

# ===== 原始指标（Raw）=====
sp_raw, pe_raw, mae_raw, r2_raw = metrics(cl_vals, fl_vals)
print("\n=== Centralized vs Federated GMM (Validation Set) ===")
print(f"[Raw]     Spearman: {sp_raw:.4f} | Pearson: {pe_raw:.4f} | MAE: {mae_raw:.6f} | R²: {r2_raw:.4f}")

# ===== Polynomial Calibration (deg=3) =====
poly = PolynomialFeatures(degree=3, include_bias=True)
X_poly = poly.fit_transform(fl_vals.to_numpy().reshape(-1, 1))

lin = LinearRegression()
lin.fit(X_poly, cl_vals)
fl_poly = lin.predict(X_poly)
sp_poly, pe_poly, mae_poly, r2_poly = metrics(cl_vals, fl_poly)
print(f"[Poly-3]  Spearman: {sp_poly:.4f} | Pearson: {pe_poly:.4f} | MAE: {mae_poly:.6f} | R²: {r2_poly:.4f}")

# ===== Isotonic Calibration =====
# 单调回归：把 FL 分数单调映射到 CL 分数空间
iso = IsotonicRegression(out_of_bounds="clip")
fl_iso = iso.fit_transform(fl_vals.to_numpy(), cl_vals.to_numpy())

sp_iso, pe_iso, mae_iso, r2_iso = metrics(cl_vals, fl_iso)
print(f"[Isotonic]Spearman: {sp_iso:.4f} | Pearson: {pe_iso:.4f} | MAE: {mae_iso:.6f} | R²: {r2_iso:.4f}")

# ===== 保存指标 =====
out_metrics = pd.DataFrame({
    "setting": ["Raw", "Poly3", "Isotonic"],
    "Spearman": [sp_raw, sp_poly, sp_iso],
    "Pearson":  [pe_raw, pe_poly, pe_iso],
    "MAE":      [mae_raw, mae_poly, mae_iso],
    "R2":       [r2_raw, r2_poly, r2_iso]
})
out_metrics_path = os.path.join(OUT_DIR, "eval_cl_vs_fl_gmm_calibrated.csv")
out_metrics.to_csv(out_metrics_path, index=False)
print(f"[SAVED] {out_metrics_path}")

# ===== 图像输出 =====
# Raw
plot_scatter(cl_vals, fl_vals,
             "CL vs FL (Raw)", os.path.join(OUT_DIR, "scatter_cl_vs_fl_gmm_raw.png"))
plot_hist(cl_vals, fl_vals,
          "Distribution (Raw)", os.path.join(OUT_DIR, "hist_cl_fl_gmm_raw.png"))

# Poly3
plot_scatter(cl_vals, fl_poly,
             "CL vs FL (Poly-3 Calibrated)", os.path.join(OUT_DIR, "scatter_cl_vs_fl_gmm_poly3.png"))
plot_hist(cl_vals, fl_poly,
          "Distribution (Poly-3 Calibrated)", os.path.join(OUT_DIR, "hist_cl_fl_gmm_poly3.png"))

# Isotonic
plot_scatter(cl_vals, fl_iso,
             "CL vs FL (Isotonic Calibrated)", os.path.join(OUT_DIR, "scatter_cl_vs_fl_gmm_isotonic.png"))
plot_hist(cl_vals, fl_iso,
          "Distribution (Isotonic Calibrated)", os.path.join(OUT_DIR, "hist_cl_fl_gmm_isotonic.png"))

print("[PLOT SAVED] raw/poly3/isotonic 散点图与分布图均已输出。")
