# -*- coding: utf-8 -*-
import os, time, json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score

# ========= 路径 =========
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
DATA_DIR = BASE_DIR / "Data"
FLDATA_DIR = DATA_DIR / "FLData"
CLDATA_DIR = DATA_DIR / "CLData"
SHARED_DIR = CURRENT_DIR / "shared"
SHARED_DIR.mkdir(parents=True, exist_ok=True)

# ========= 参数 =========
K = 16
n_features = 14  # 你模型里使用的特征数
float_bytes = 8  # float64
n_clients = 8

def estimate_gmm_comm_cost(n_components, n_features, cov_type='full', float_bytes=8):
    """计算通信量"""
    if cov_type == 'full':
        cov_elems = n_features * n_features
    elif cov_type == 'diag':
        cov_elems = n_features
    else:
        raise ValueError
    weights = n_components
    means   = n_components * n_features
    covs    = n_components * cov_elems
    return (weights + means + covs) * float_bytes  # bytes

def metrics(y_true, y_pred):
    sp = spearmanr(y_true, y_pred).correlation
    pe = pearsonr(y_true, y_pred)[0]
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return sp, pe, mae, r2

# ========= 数据读取 =========
t0 = time.perf_counter()
cl_path = BASE_DIR / "CL_GMM" / "shared" / "reliability_gmm_val.csv"
fl_path = BASE_DIR / "FL_GMM" / "shared" / "reliability_gmm_val.csv"
cl = pd.read_csv(cl_path)
fl = pd.read_csv(fl_path)
y_true = cl["reliability"].values
y_pred = fl["reliability"].values[:len(y_true)]

# ========= Raw =========
sp_r, pe_r, mae_r, r2_r = metrics(y_true, y_pred)

# ========= Poly3 =========
poly = PolynomialFeatures(degree=3, include_bias=True)
Xp = poly.fit_transform(y_pred.reshape(-1, 1))
lin = LinearRegression().fit(Xp, y_true)
y_poly = lin.predict(Xp)
sp_p, pe_p, mae_p, r2_p = metrics(y_true, y_poly)

# ========= Isotonic =========
iso = IsotonicRegression(out_of_bounds="clip")
y_iso = iso.fit_transform(y_pred, y_true)
sp_i, pe_i, mae_i, r2_i = metrics(y_true, y_iso)

t1 = time.perf_counter()
time_sec = t1 - t0

# ========= 通信量估算 =========
cov_type = "full"
bytes_per_client = estimate_gmm_comm_cost(K, n_features, cov_type, float_bytes)
comm_kb_total = bytes_per_client * n_clients / 1024.0

# ========= 保存结果 =========
res = pd.DataFrame([{
    "Spearman_Raw": sp_r, "Pearson_Raw": pe_r, "MAE_Raw": mae_r, "R2_Raw": r2_r,
    "Spearman_Poly": sp_p, "Pearson_Poly": pe_p, "MAE_Poly": mae_p, "R2_Poly": r2_p,
    "Spearman_Iso": sp_i, "Pearson_Iso": pe_i, "MAE_Iso": mae_i, "R2_Iso": r2_i,
    "time_sec": time_sec,
    "comm_kb_total": comm_kb_total
}])
outp = SHARED_DIR / "compare_cl_fl_gmm_basic.csv"
res.to_csv(outp, index=False)
print(f"[SAVED] {outp}")
print(res)
