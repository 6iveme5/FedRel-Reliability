# -*- coding: utf-8 -*-
"""
Centralized GMM baseline
- 读取同级 Data 目录下的 train/val CSV
- 用 BIC 选 GMM 组件数并拟合
- 计算 train/val 的密度分数并做 0-1 归一化（基于 train）
- 可选：与联邦版结果做对齐并输出指标
- 新增：估算计算复杂度（computation）与通信复杂度（communication）
"""

import argparse
import os
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr, pearsonr


# =========================
# 路径与数据工具
# =========================
def find_data_paths(base_dir: Path):
    """
    优先：
      Data/trainData_cleaned.csv
      Data/valData_cleaned.csv
    若不存在，回退：
      Data/CLData/trainData_cleaned.csv
      Data/CLData/valData_cleaned.csv
    """
    candidates = [
        (base_dir / "Data" / "trainData_cleaned.csv",
         base_dir / "Data" / "valData_cleaned.csv"),
        (base_dir / "Data" / "CLData" / "trainData_cleaned.csv",
         base_dir / "Data" / "CLData" / "valData_cleaned.csv"),
    ]
    for tr, va in candidates:
        if tr.exists() and va.exists():
            return tr, va
    raise FileNotFoundError(
        "未找到数据文件，请确认以下任一路径存在：\n"
        f" - {candidates[0][0]}\n - {candidates[0][1]}\n"
        f" - {candidates[1][0]}\n - {candidates[1][1]}\n"
    )


def select_feature_columns(df: pd.DataFrame, label_col: str = None, drop_cols: list = None):
    """
    选择特征列：
    - 默认使用数值列
    - 若提供 label_col，则会从特征中移除
    - 可通过 drop_cols 额外移除（例如 ID、时间戳）
    """
    if drop_cols is None:
        drop_cols = []
    use_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in drop_cols:
        if c in use_cols:
            use_cols.remove(c)
    if label_col and label_col in use_cols:
        use_cols.remove(label_col)
    if not use_cols:
        raise ValueError("未找到可用的数值型特征列。")
    return use_cols


# =========================
# 复杂度估计工具
# =========================
def _per_iter_cost(n, d, k, covariance_type):
    """
    估算单次 EM 迭代的主导运算量（数量级），返回一个 dict，单位为“抽象算子数”（~乘加）。
    """
    if covariance_type == "full":
        # E-step: O(n k d^2), M-step: O(n k d^2) + O(k d^3)
        return {
            "E_step_ops": n * k * (d ** 2),
            "M_step_ops": n * k * (d ** 2) + k * (d ** 3),
            "total_iter_ops": 2 * n * k * (d ** 2) + k * (d ** 3),
        }
    elif covariance_type in ("diag", "spherical"):
        # E-step: O(n k d), M-step: O(n k d)
        return {
            "E_step_ops": n * k * d,
            "M_step_ops": n * k * d,
            "total_iter_ops": 2 * n * k * d,
        }
    elif covariance_type == "tied":
        # 共享协方差，数量级接近 full；用接近 full 的保守估计
        return {
            "E_step_ops": n * k * (d ** 2),
            "M_step_ops": n * k * (d ** 2) + (d ** 3),  # 共享一次 d^3
            "total_iter_ops": 2 * n * k * (d ** 2) + (d ** 3),
        }
    else:
        # 兜底：按 full 估
        return {
            "E_step_ops": n * k * (d ** 2),
            "M_step_ops": n * k * (d ** 2) + k * (d ** 3),
            "total_iter_ops": 2 * n * k * (d ** 2) + k * (d ** 3),
        }


def _score_ops(n_total, d, k, covariance_type):
    """
    估算 score_samples 的开销（一次性），按数量级。
    """
    if covariance_type == "full":
        return n_total * k * (d ** 2)
    elif covariance_type in ("diag", "spherical"):
        return n_total * k * d
    elif covariance_type == "tied":
        return n_total * k * (d ** 2)
    else:
        return n_total * k * (d ** 2)


def estimate_gmm_complexity(n_tr, n_va, d, chosen_k, bic_table_with_iters, covariance_type):
    """
    汇总复杂度：
    - 训练+BIC搜索（对每个 k 的 EM 迭代开销求和）
    - 评分（train+val 的 score_samples）
    - 预处理（StandardScaler / MinMaxScaler，数量级 O(n d)）
    - 通信复杂度（集中式：0）
    """
    # 预处理：两个 O(n d)（标准化 + 0-1 映射），对 train/val 各做一次
    preprocess_ops = 2 * n_tr * d + 2 * n_va * d

    # 训练+BIC 搜索（逐 k 累加）
    train_ops = 0
    per_k_detail = []
    for row in bic_table_with_iters:
        k = int(row["n_components"])
        bic = float(row["BIC"])
        iters = int(row.get("n_iter", 0) or 0)
        I = iters if iters > 0 else 100  # 若取不到，按 100 次保守估计
        per_iter = _per_iter_cost(n_tr, d, k, covariance_type)
        total_k = I * per_iter["total_iter_ops"]
        train_ops += total_k
        per_k_detail.append({
            "k": k,
            "iters": I,
            "approx_ops": int(total_k)
        })

    # 评分：对 train+val，用最终 k*
    score_ops = _score_ops(n_tr + n_va, d, chosen_k, covariance_type)

    # 总计
    total_ops = int(preprocess_ops + train_ops + score_ops)

    return {
        "problem_size": {
            "n_train": int(n_tr),
            "n_val": int(n_va),
            "d": int(d),
            "k_star": int(chosen_k),
            "covariance_type": covariance_type
        },
        "preprocess_ops": int(preprocess_ops),
        "training_ops": int(train_ops),
        "training_per_k_detail": per_k_detail,
        "scoring_ops": int(score_ops),
        "total_ops": total_ops,
        "communication": {
            "network_bytes": 0,
            "note": "集中式基线：无跨设备网络通信；仅本地磁盘 I/O。"
        }
    }


# =========================
# 训练与评估
# =========================
def fit_gmm_with_bic(X, component_grid=(1, 2, 4, 8, 16), covariance_type="full",
                     random_state=42, max_components_cap=True):
    """
    用 BIC 选择 n_components。为防止样本过少，按需截断组件数。
    返回：best_model, bic_list（字典，含 n_iter）
    """
    n_samples = X.shape[0]
    grid = [k for k in component_grid if k >= 1]
    if max_components_cap:
        # 组件数不超过样本数的 1/10，至少为 1
        cap = max(1, n_samples // 10)
        grid = [k for k in grid if k <= cap] or [1]

    models = []
    bic_list = []
    for k in grid:
        gm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state
        )
        gm.fit(X)
        bic = gm.bic(X)
        models.append(gm)
        bic_list.append({
            "n_components": int(k),
            "BIC": float(bic),
            "n_iter": int(getattr(gm, "n_iter_", 0) or 0)
        })

    # 选 BIC 最小
    best_idx = int(np.argmin([row["BIC"] for row in bic_list]))
    return models[best_idx], bic_list


def eval_against_ref(y_ref: np.ndarray, y_pred: np.ndarray):
    """
    计算 Spearman、Pearson、MAE、R²
    """
    sp = spearmanr(y_ref, y_pred).correlation
    pe = pearsonr(y_ref, y_pred).correlation
    mae = mean_absolute_error(y_ref, y_pred)
    r2 = r2_score(y_ref, y_pred)
    return sp, pe, mae, r2


# =========================
# 主流程
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_col", type=str, default=None,
                        help="可选，标签列名（若仅作密度分数，不需要）")
    parser.add_argument("--drop_cols", type=str, default="",
                        help="可选，要从特征中移除的列名，逗号分隔，如: id,patient_id")
    parser.add_argument("--fed_val_csv", type=str, default=None,
                        help="可选，联邦版 GMM 验证集可靠性文件路径（用于集中式 vs 联邦式对齐评估）")
    parser.add_argument("--fed_score_col", type=str, default="reliability",
        help="联邦版文件中的分数字段名（默认 reliability）")
    parser.add_argument("--id_col", type=str, default=None,
                        help="可选，用于与联邦结果对齐的样本 ID 列名（两侧需一致）")
    parser.add_argument("--covariance_type", type=str, default="full",
                        choices=["full", "tied", "diag", "spherical"])
    parser.add_argument("--components", type=str, default="1,2,4,8,16",
                        help="候选组件数，逗号分隔")
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    work_dir = Path(__file__).resolve().parent
    base_dir = work_dir.parent  # 与 CL_GMM 同级
    shared_dir = work_dir / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)

    # 读取数据
    train_path, val_path = find_data_paths(base_dir)
    print(f"[DATA] train: {train_path}")
    print(f"[DATA]  val : {val_path}")
    df_tr = pd.read_csv(train_path)
    df_va = pd.read_csv(val_path)

    # 选特征
    drop_cols = [c.strip() for c in args.drop_cols.split(",") if c.strip()]
    feat_cols = select_feature_columns(df_tr, label_col=args.label_col, drop_cols=drop_cols)
    print(f"[INFO] 使用特征列数: {len(feat_cols)}")
    print(f"[INFO] 特征列示例: {feat_cols[:5]}")

    X_tr = df_tr[feat_cols].values
    X_va = df_va[feat_cols].values

    # 标准化（基于训练集）
    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X_tr)
    X_va_std = scaler.transform(X_va)

    # 拟合 GMM（用 BIC 选组件数）
    component_grid = tuple(int(x) for x in args.components.split(",") if x.strip())
    gmm, bic_list = fit_gmm_with_bic(
        X_tr_std,
        component_grid=component_grid,
        covariance_type=args.covariance_type,
        random_state=args.random_state
    )
    print("[MODEL] GMM BIC 候选：", bic_list)
    best_k = gmm.n_components
    print(f"[MODEL] 选择的 n_components = {best_k}, covariance_type = {args.covariance_type}")

    # 保存 BIC 表（含每个 k 的迭代次数）
    bic_df = pd.DataFrame(bic_list)  # 列: n_components, BIC, n_iter
    bic_csv_path = shared_dir / "gmm_bic_table.csv"
    bic_df.to_csv(bic_csv_path, index=False)

    # 计算密度分数（对数似然）
    train_ll = gmm.score_samples(X_tr_std)
    val_ll = gmm.score_samples(X_va_std)

    # 用训练集分数做 MinMax 到 0-1，再映射到验证集（保持可比）
    mm = MinMaxScaler()
    train_rel = mm.fit_transform(train_ll.reshape(-1, 1)).ravel()
    val_rel = mm.transform(val_ll.reshape(-1, 1)).ravel()

    # 组织输出 DataFrame
    out_tr = pd.DataFrame({
        "reliability": train_rel
    })
    out_va = pd.DataFrame({
        "reliability": val_rel
    })

    # 若提供 id 列，则带上，便于与联邦结果对齐
    if args.id_col:
        if args.id_col in df_tr.columns:
            out_tr[args.id_col] = df_tr[args.id_col].values
        if args.id_col in df_va.columns:
            out_va[args.id_col] = df_va[args.id_col].values

    # 保存结果
    p_tr = shared_dir / "reliability_gmm_train.csv"
    p_va = shared_dir / "reliability_gmm_val.csv"
    out_tr.to_csv(p_tr, index=False)
    out_va.to_csv(p_va, index=False)
    print(f"[SAVED] {p_tr}")
    print(f"[SAVED] {p_va}")

    # 汇总信息
    summary = {
        "train_samples": int(X_tr.shape[0]),
        "val_samples": int(X_va.shape[0]),
        "n_features": int(X_tr.shape[1]),
        "gmm_n_components": int(best_k),
        "covariance_type": args.covariance_type,
        "random_state": args.random_state,
        "paths": {
            "train_csv": str(p_tr),
            "val_csv": str(p_va),
            "bic_csv": str(bic_csv_path)
        }
    }

    # === 新增：复杂度估计 ===
    complexity = estimate_gmm_complexity(
        n_tr=X_tr.shape[0],
        n_va=X_va.shape[0],
        d=X_tr.shape[1],
        chosen_k=best_k,
        bic_table_with_iters=bic_list,
        covariance_type=args.covariance_type
    )
    summary["complexity"] = complexity

    (shared_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[SUMMARY]")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # 可选：与联邦版验证集做对齐评估
    if args.fed_val_csv and Path(args.fed_val_csv).exists():
        df_fed = pd.read_csv(args.fed_val_csv)
        if args.id_col and (args.id_col in out_va.columns) and (args.id_col in df_fed.columns):
            # 通过 ID 对齐
            merged = pd.merge(out_va[[args.id_col, "reliability"]],
                              df_fed[[args.id_col, args.fed_score_col]],
                              on=args.id_col, how="inner", suffixes=("_cl", "_fed"))
            y_ref = merged["reliability_fed"].values
            y_pred = merged["reliability_cl"].values
        else:
            # 无 ID：按最小长度截断并假设同序
            n = min(len(out_va), len(df_fed))
            y_ref = df_fed[args.fed_score_col].values[:n]
            y_pred = out_va["reliability"].values[:n]

        sp, pe, mae, r2 = eval_against_ref(y_ref, y_pred)
        print("\n[CL vs Fed] （验证集可靠性分数对齐后）")
        print(f"Spearman={sp:.4f}, Pearson={pe:.4f}, MAE={mae:.6f}, R²={r2:.4f}")

        # 保存评估结果
        pd.DataFrame({
            "metric": ["Spearman", "Pearson", "MAE", "R2"],
            "value": [sp, pe, mae, r2]
        }).to_csv(shared_dir / "eval_cl_vs_fed_val.csv", index=False)
        print(f"[SAVED] {shared_dir / 'eval_cl_vs_fed_val.csv'}")


if __name__ == "__main__":
    # 让相对路径更稳
    sys.setrecursionlimit(1000000)
    main()
