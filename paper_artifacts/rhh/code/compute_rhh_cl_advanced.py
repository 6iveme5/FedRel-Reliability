# -*- coding: utf-8 -*-
"""
compute_rhh_cl_advanced.py

在集中式数据上计算高级版 RHH 分数，包括：
- s_nn_global
- s_knn_global
- s_kernel_global
- s_count_global
- s_count_adapt_global

并额外估算：
- 总运行时间 time_sec
- 理论计算量 compute_ops / compute_gop
- 通信开销（CL 场景下为 0）

输入：
- densityMeasure/Data/CLData/trainData_cleaned.csv
- densityMeasure/Data/CLData/valData_cleaned.csv

输出：
- densityMeasure/CL_RHH/results/RHH_GLOBAL_TEST_SCORES_CL_b{BITS}.npz
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
import time  # 新增：用于计时

# ===================== 配置区 =====================

# 当前脚本所在目录：CHUC/densityMeasure/CL_RHH
CURRENT_DIR = Path(__file__).resolve().parents[0]

# densityMeasure 根目录：CHUC/densityMeasure
ROOT_DIR = CURRENT_DIR.parents[0]

# CL 数据路径
TRAIN_CSV = ROOT_DIR / "Data" / "CLData" / "trainData_cleaned.csv"
TEST_CSV  = ROOT_DIR / "Data" / "CLData" / "valData_cleaned.csv"

# 标签列与需要排除的列
LABEL_COL = "outcomeType"
EXCLUDE_FEATURE_COLS = ["outcomeType", "lengthofStay"]

# RHH 参数
BITS = 256          # 哈希长度，和 FL_RHH 保持一致
K_NEIGHBORS = 10    # KNN 中的 K
RANDOM_SEED = 42

# 输出目录
OUT_DIR = CURRENT_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCALER_PKL = OUT_DIR / "scaler_rhh_cl_advanced.pkl"
HYPERPLANES_NPY = OUT_DIR / f"hyperplanes_rhh_cl_b{BITS}.npy"
OUT_NPZ = OUT_DIR / f"RHH_GLOBAL_TEST_SCORES_CL_b{BITS}.npz"


# ===================== 工具函数 =====================

def load_cl_data(train_csv: Path, test_csv: Path):
    """读取 CL 训练集与测试集，并拆分特征 / 标签"""
    train_df = pd.read_csv(train_csv)
    test_df  = pd.read_csv(test_csv)

    for col in [LABEL_COL]:
        if col not in train_df.columns:
            raise ValueError(f"标签列 {col} 不在训练集中")
        if col not in test_df.columns:
            raise ValueError(f"标签列 {col} 不在测试集中")

    all_cols = list(train_df.columns)
    feature_cols = [c for c in all_cols if c not in EXCLUDE_FEATURE_COLS]

    print(f"[INFO] 使用特征列 {len(feature_cols)} 个：{feature_cols}")

    X_train = train_df[feature_cols].values.astype(float)
    X_test  = test_df[feature_cols].values.astype(float)
    y_train = train_df[LABEL_COL].values
    y_test  = test_df[LABEL_COL].values

    return X_train, y_train, X_test, y_test, feature_cols


def standardize_and_l2_normalize(X_train, X_test):
    """全局标准化 + L2 归一化"""
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    def l2_norm(x):
        norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return x / norm

    X_train_norm = l2_norm(X_train_std)
    X_test_norm = l2_norm(X_test_std)
    return X_train_norm, X_test_norm, scaler


def generate_hyperplanes(n_features: int, n_bits: int, seed: int = 42):
    """生成随机超平面矩阵 W: [d, bits]"""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal(size=(n_features, n_bits))
    return W


def compute_hash_codes(X, W):
    """X: [N, d], W: [d, bits] -> H: [N, bits] (0/1)"""
    proj = X @ W
    H = (proj >= 0).astype(np.uint8)
    return H


def hash_matrix_to_keys(H):
    """将 0/1 哈希向量转成字符串 key"""
    return ["".join(row.astype(str)) for row in H]


def build_bucket_index(train_keys):
    """根据训练集哈希 key 建桶：key -> indices"""
    buckets = {}
    for idx, k in enumerate(train_keys):
        if k not in buckets:
            buckets[k] = []
        buckets[k].append(idx)
    return buckets


def l2_distance(a, b):
    """计算 a 到 b 的 L2 距离，a: [d], b: [N, d]"""
    diff = b - a
    return np.sqrt(np.sum(diff * diff, axis=1))


# ===================== 主流程 =====================

def main():
    # —— 计时开始 ——
    t0 = time.time()

    print("[INFO] 载入 CL 训练集与测试集...")
    X_train, y_train, X_test, y_test, feature_cols = load_cl_data(TRAIN_CSV, TEST_CSV)
    print(f"[INFO] 训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"[INFO] 测试集: X={X_test.shape},  y={y_test.shape}")

    print("[INFO] 标准化 + L2 归一化...")
    X_train_norm, X_test_norm, scaler = standardize_and_l2_normalize(X_train, X_test)
    joblib.dump(scaler, SCALER_PKL)
    print(f"[INFO] scaler 已保存到: {SCALER_PKL}")

    # 超平面
    if HYPERPLANES_NPY.exists():
        W = np.load(HYPERPLANES_NPY)
        print(f"[INFO] 复用已有超平面: {HYPERPLANES_NPY}, 形状={W.shape}")
    else:
        print("[INFO] 生成新的随机超平面...")
        W = generate_hyperplanes(X_train_norm.shape[1], BITS, seed=RANDOM_SEED)
        np.save(HYPERPLANES_NPY, W)
        print(f"[INFO] hyperplanes 已保存到: {HYPERPLANES_NPY}")

    print("[INFO] 计算训练集与测试集的哈希...")
    H_train = compute_hash_codes(X_train_norm, W)
    H_test  = compute_hash_codes(X_test_norm, W)

    train_keys = hash_matrix_to_keys(H_train)
    test_keys  = hash_matrix_to_keys(H_test)

    print("[INFO] 构建桶索引...")
    buckets = build_bucket_index(train_keys)
    print(f"[INFO] 桶数量: {len(buckets)}")

    N_train = X_train_norm.shape[0]
    N_test = X_test_norm.shape[0]
    d = X_train_norm.shape[1]

    # 结果数组
    s_nn_global = np.zeros(N_test, dtype=float)
    s_knn_global = np.zeros(N_test, dtype=float)
    s_count_global = np.zeros(N_test, dtype=float)

    # 先做一遍最近邻与 KNN，顺便收集最近邻距离，用于后面核函数的 sigma
    nn_dist_list = []

    print("[INFO] 第一遍：计算最近邻、KNN 与计数分数...")
    for i in range(N_test):
        x = X_test_norm[i]
        key = test_keys[i]

        # 候选集：优先同桶，如果桶为空，则退化为全训练集
        if key in buckets and len(buckets[key]) > 0:
            idxs = buckets[key]
        else:
            idxs = range(X_train_norm.shape[0])

        X_cand = X_train_norm[idxs]
        dists = l2_distance(x, X_cand)

        # 最近邻
        d_sorted = np.sort(dists)
        d_nn = d_sorted[0]
        nn_dist_list.append(d_nn)

        # 最近邻分数：距离越小分数越大，取负号
        s_nn_global[i] = -d_nn

        # KNN 均值分数
        k = min(K_NEIGHBORS, len(d_sorted))
        d_knn_mean = np.mean(d_sorted[:k])
        s_knn_global[i] = -d_knn_mean

        # 桶计数
        s_count_global[i] = float(len(idxs))

        if (i + 1) % 200 == 0 or i == N_test - 1:
            print(f"  已处理 {i + 1}/{N_test} 个样本")

    nn_dist_array = np.array(nn_dist_list)
    sigma = np.median(nn_dist_array) + 1e-12
    print(f"[INFO] 最近邻距离中位数 sigma = {sigma:.6f}")

    # 第二遍：计算 kernel 密度与自适应计数
    s_kernel_global = np.zeros(N_test, dtype=float)
    s_count_adapt_global = np.zeros(N_test, dtype=float)

    mean_count = np.mean(s_count_global)
    print(f"[INFO] 平均桶大小 mean_count = {mean_count:.2f}")

    print("[INFO] 第二遍：计算 kernel 分数与自适应计数分数...")
    for i in range(N_test):
        x = X_test_norm[i]
        key = test_keys[i]

        if key in buckets and len(buckets[key]) > 0:
            idxs = buckets[key]
        else:
            idxs = range(X_train_norm.shape[0])

        X_cand = X_train_norm[idxs]
        dists = l2_distance(x, X_cand)

        # kernel 分数：越近的点权重越大
        w = np.exp(- (dists ** 2) / (2 * sigma ** 2))
        s_kernel_global[i] = float(np.mean(w))

        # 自适应计数：与平均桶大小比较
        s_count_adapt_global[i] = float(len(idxs) / (mean_count + 1e-12))

        if (i + 1) % 200 == 0 or i == N_test - 1:
            print(f"  已处理 {i + 1}/{N_test} 个样本")

    print("[INFO] 统计信息：")
    print(f"  s_nn_global      min={s_nn_global.min():.4f}, max={s_nn_global.max():.4f}")
    print(f"  s_knn_global     min={s_knn_global.min():.4f}, max={s_knn_global.max():.4f}")
    print(f"  s_kernel_global  min={s_kernel_global.min():.4f}, max={s_kernel_global.max():.4f}")
    print(f"  s_count_global   min={s_count_global.min():.1f}, max={s_count_global.max():.1f}")
    print(f"  s_count_adapt_global min={s_count_adapt_global.min():.4f}, max={s_count_adapt_global.max():.4f}")

    # —— 计时结束 ——
    time_sec = time.time() - t0
    print(f"[INFO] CL-RHH 全流程总时间 time_sec = {time_sec:.3f} s")

    # ======== 估算计算量（Compute）========
    # 这里用简单上界：对所有训练和测试样本生成 hash 的内积算子量
    # Ops ≈ (N_train + N_test) * BITS * 2 * d  （乘 + 加）
    compute_ops = float((N_train + N_test) * BITS * 2 * d)
    compute_gop = compute_ops / 1e9
    print(f"[INFO] 估算计算量 compute_ops = {compute_ops:.3e}, 即 compute_gop ≈ {compute_gop:.4f} GOp")

    # ======== 通信量（CL 场景为 0）========
    comm_bytes_total = 0
    comm_kb_total = 0.0
    print("[INFO] CL-RHH 场景下额外通信量 comm_kb_total = 0.0 KB (数据已集中在服务器)")

    # 保存 npz，key 命名与 FL_RHH 对齐，并加入时间与计算、通信信息
    np.savez(
        OUT_NPZ,
        s_nn_global=s_nn_global,
        s_knn_global=s_knn_global,
        s_kernel_global=s_kernel_global,
        s_count_global=s_count_global,
        s_count_adapt_global=s_count_adapt_global,
        bits=BITS,
        k_neighbors=K_NEIGHBORS,
        sigma=sigma,
        n_train=N_train,
        n_test=N_test,
        n_features=d,
        time_sec=time_sec,
        compute_ops=compute_ops,
        compute_gop=compute_gop,
        comm_bytes_total=comm_bytes_total,
        comm_kb_total=comm_kb_total,
    )
    print(f"[INFO] 已保存 CL-RHH 高级分数与开销信息到: {OUT_NPZ}")


if __name__ == "__main__":
    main()
