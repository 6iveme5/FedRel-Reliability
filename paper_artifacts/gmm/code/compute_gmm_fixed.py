# -*- coding: utf-8 -*-
"""
Centralized GMM (Fixed-k, Fixed-d) without BIC search
- 读取 Data 下的 train/val
- 自动选择 d 个数值特征（可通过 --d 设置目标维度）
- 训练单个 GMM（固定 k，不做 BIC）
- 用训练集 log-density 拟合 MinMax，导出 0-1 可靠性
- 估算计算开销（基于 gmm.n_iter_）与通信（集中式为 0）
- 输出 JSON/CSV 到 CL_GMM/shared
"""

import argparse
import os
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr, pearsonr

# ===== 路径 =====
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR    = CURRENT_DIR.parent
DATA_DIR    = BASE_DIR / "Data"
CLDATA_DIR  = DATA_DIR / "CLData"
SHARED_DIR  = CURRENT_DIR / "shared"
SHARED_DIR.mkdir(parents=True, exist_ok=True)

# ===== 工具：找数据 =====
def find_data_paths(base_dir: Path):
    cands = [
        (base_dir / "Data" / "trainData_cleaned.csv",
         base_dir / "Data" / "valData_cleaned.csv"),
        (base_dir / "Data" / "CLData" / "trainData_cleaned.csv",
         base_dir / "Data" / "CLData" / "valData_cleaned.csv"),
    ]
    for tr, va in cands:
        if tr.exists() and va.exists():
            return tr, va
    raise FileNotFoundError(
        "未找到数据文件：\n"
        f" - {cands[0][0]}\n - {cands[0][1]}\n"
        f" - {cands[1][0]}\n - {cands[1][1]}\n"
    )

# ===== 工具：选择 d 个数值特征 =====
def select_numeric_features(df: pd.DataFrame, d_target: int, prefer: list = None):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError("未找到数值型列。")
    # 优先保留 prefer 中存在的列
    ordered = []
    prefer = prefer or []
    for c in prefer:
        if c in num_cols and c not in ordered:
            ordered.append(c)
    # 补齐剩余
    for c in num_cols:
        if c not in ordered:
            ordered.append(c)
    if len(ordered) < d_target:
        raise ValueError(f"可用数值列不足 {d_target} 个，仅有 {len(ordered)} 个。")
    return ordered[:d_target]

# ===== 复杂度估计工具 =====
def per_iter_cost_local(n, d, k, covariance_type):
    if covariance_type == 'full':
        return 2 * n * k * (d ** 2) + k * (d ** 3)  # 主导项数量级
    elif covariance_type == 'diag':
        return 2 * n * k * d
    else:
        raise ValueError("covariance_type 仅支持 full/diag")

def score_ops(n, d, k, covariance_type):
    if covariance_type == 'full':
        return n * k * (d ** 2)
    elif covariance_type == 'diag':
        return n * k * d
    else:
        raise ValueError("covariance_type 仅支持 full/diag")

def human_ops(n_ops: int):
    if n_ops >= 10**9:
        return f"{n_ops/1e9:.3f} GOp"
    if n_ops >= 10**6:
        return f"{n_ops/1e6:.3f} MOp"
    if n_ops >= 10**3:
        return f"{n_ops/1e3:.3f} KOp"
    return str(n_ops)

# ===== 指标（可选对齐其它版本用）=====
def metrics(y_true, y_pred):
    sp = spearmanr(y_true, y_pred, nan_policy="omit").correlation
    pe = pearsonr(y_true, y_pred)[0]
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return sp, pe, mae, r2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=16, help="GMM 分量数（默认 16）")
    parser.add_argument("--d", type=int, default=16, help="使用的数值特征维度（默认 16）")
    parser.add_argument("--cov", type=str, default="full", choices=["full","diag"])
    parser.add_argument("--reg_covar", type=float, default=1e-6)
    parser.add_argument("--max_iter", type=int, default=200)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    # 读取数据
    train_path, val_path = find_data_paths(BASE_DIR)
    df_tr = pd.read_csv(train_path)
    df_va = pd.read_csv(val_path)
    print(f"[DATA] train: {train_path}")
    print(f"[DATA]  val : {val_path}")

    # 选择 d 个数值特征（优先保留常用医疗字段）
    prefer_cols = [
        'patientGender','patientAge','glasgowScale','hematocrit','hemoglobin',
        'leucocitos','lymphocytes','urea','creatinine','platelets','diuresis',
        'SBP','DBP','glasgowScale_missing'
    ]
    feat_cols = select_numeric_features(df_tr, d_target=args.d, prefer=prefer_cols)
    print(f"[INFO] 使用特征列数: {len(feat_cols)}")
    print(f"[INFO] 特征列: {feat_cols}")

    X_tr = df_tr[feat_cols].astype(float).values
    X_va = df_va[feat_cols].astype(float).values
    n_train, n_val, d_used = X_tr.shape[0], X_va.shape[0], X_tr.shape[1]
    k = args.k

    # 标准化
    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X_tr)
    X_va_std = scaler.transform(X_va)

    # 训练固定 k 的 GMM（无 BIC）
    gmm = GaussianMixture(
        n_components=k,
        covariance_type=args.cov,
        reg_covar=args.reg_covar,
        random_state=args.random_state,
        init_params='kmeans',
        max_iter=args.max_iter
    )
    gmm.fit(X_tr_std)
    n_iter = int(getattr(gmm, "n_iter_", 0) or 0)
    print(f"[MODEL] GMM 训练完成: k={k}, cov={args.cov}, n_iter={n_iter}")

    # 计算 log-density
    tr_logdens = gmm.score_samples(X_tr_std).reshape(-1, 1)
    va_logdens = gmm.score_samples(X_va_std).reshape(-1, 1)

    # 训练集拟合 MinMax，导出 0-1 可靠性
    mm = MinMaxScaler().fit(tr_logdens)
    tr_rel = mm.transform(tr_logdens).ravel()
    va_rel = mm.transform(va_logdens).ravel()

    p_tr = SHARED_DIR / "reliability_gmm_train.csv"
    p_va = SHARED_DIR / "reliability_gmm_val.csv"
    pd.DataFrame({"reliability": tr_rel}).to_csv(p_tr, index=False)
    pd.DataFrame({"reliability": va_rel}).to_csv(p_va, index=False)
    print(f"[SAVED] {p_tr}")
    print(f"[SAVED] {p_va}")

    # ===== 复杂度估计（基于真实 n_iter）=====
    # 预处理：fit+transform ~ 2 * n_train * d
    preprocess_ops = 2 * n_train * d_used

    # 训练：n_iter * (主导项)
    training_ops = n_iter * per_iter_cost_local(n_train, d_used, k, args.cov)

    # 打分：训练与验证
    scoring_ops = score_ops(n_train + n_val, d_used, k, args.cov)

    # 总计
    total_ops = int(preprocess_ops + training_ops + scoring_ops)

    # ===== 通信（集中式为 0）=====
    communication = {
        "network_bytes": 0,
        "note": "集中式：无跨设备网络通信；仅本地磁盘 I/O。"
    }

    # ===== 汇总 JSON =====
    summary = {
        "timestamp": datetime.now().isoformat(timespec='seconds'),
        "setting": {
            "mode": "CL-Fixed",
            "k": k,
            "d": d_used,
            "covariance_type": args.cov,
            "reg_covar": args.reg_covar,
            "max_iter": args.max_iter,
            "random_state": args.random_state
        },
        "problem_size": {
            "n_train": n_train,
            "n_val": n_val
        },
        "paths": {
            "train_csv": str(p_tr),
            "val_csv": str(p_va)
        },
        "complexity": {
            "preprocess_ops": int(preprocess_ops),
            "training_ops": int(training_ops),
            "scoring_ops": int(scoring_ops),
            "total_ops": int(total_ops),
            "human_readable": {
                "preprocess": human_ops(int(preprocess_ops)),
                "training": human_ops(int(training_ops)),
                "scoring": human_ops(int(scoring_ops)),
                "total": human_ops(int(total_ops))
            },
            "training_detail": {
                "n_iter": n_iter,
                "per_iter_formula": "full: 2*n*k*d^2 + k*d^3 ; diag: 2*n*k*d"
            }
        },
        "communication": communication
    }

    json_path = SHARED_DIR / "run_summary_cl_gmm_fixed.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {json_path}")

    # ===== 细节 CSV（便于画图或并表）=====
    rows = [
        {"phase": "preprocess", "approx_ops": int(preprocess_ops), "note": "fit+transform"},
        {"phase": "training",   "approx_ops": int(training_ops),   "note": f"n_iter={n_iter}"},
        {"phase": "scoring",    "approx_ops": int(scoring_ops),    "note": "train+val"},
        {"phase": "total",      "approx_ops": int(total_ops),      "note": ""},
        {"phase": "comm",       "approx_ops": 0,                   "note": "network bytes = 0"},
    ]
    csv_path = SHARED_DIR / "complexity_breakdown_cl_gmm_fixed.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"[SAVED] {csv_path}")

    # 友好打印
    print("\n[COMPLEXITY] human-readable")
    for k_, v in summary["complexity"]["human_readable"].items():
        print(f"  {k_:10s}: {v}")
    print("\n[COMM] human-readable")
    print("  network: 0 bytes (centralized)")

if __name__ == "__main__":
    main()
