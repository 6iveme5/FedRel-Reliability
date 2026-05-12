import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

# ===================== 配置区 =====================

# 这里指向 CHUC/densityMeasure
ROOT_DIR = Path(__file__).resolve().parents[1]

# CL 数据在 densityMeasure/Data/CLData 下
TRAIN_CSV = ROOT_DIR / "Data" / "CLData" / "trainData_cleaned.csv"
TEST_CSV  = ROOT_DIR / "Data" / "CLData" / "valData_cleaned.csv"

LABEL_COL = "outcomeType"
EXCLUDE_FEATURE_COLS = ["outcomeType", "lengthofStay"]

# RHH 超平面参数
N_BITS = 64          # hash 长度，可以改成 128
RANDOM_SEED = 42     # 固定随机种子，保证复现

# 结果输出路径
OUT_DIR = ROOT_DIR / "densityMeasure" / "CL_RHH" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RELIAB_NPY = OUT_DIR / "reliability_rhh_cl.npy"
RELIAB_CSV = OUT_DIR / "reliability_rhh_cl.csv"
SCALER_PKL = OUT_DIR / "scaler_rhh_cl.pkl"
HYPERPLANES_NPY = OUT_DIR / "hyperplanes_rhh_cl.npy"


# ===================== 核心函数 =====================

def load_cl_data(train_csv: Path, test_csv: Path, label_col: str):
    """读取 CL 训练集和测试集，并拆分特征 / 标签"""
    train_df = pd.read_csv(train_csv)
    test_df  = pd.read_csv(test_csv)

    if label_col not in train_df.columns:
        raise ValueError(f"标签列 '{label_col}' 不在训练集列名中：{list(train_df.columns)}")

    if label_col not in test_df.columns:
        raise ValueError(f"标签列 '{label_col}' 不在测试集列名中：{list(test_df.columns)}")

    # 所有列
    all_cols = list(train_df.columns)

    # 特征列 = 所有列减去排除的列
    feature_cols = [c for c in all_cols if c not in EXCLUDE_FEATURE_COLS]

    print(f"[INFO] 使用的特征列有 {len(feature_cols)} 个：{feature_cols}")

    X_train = train_df[feature_cols].values.astype(float)
    y_train = train_df[label_col].values

    X_test = test_df[feature_cols].values.astype(float)
    y_test = test_df[label_col].values

    return X_train, y_train, X_test, y_test, feature_cols


def standardize_and_l2_normalize(X_train, X_test):
    """全局标准化 + L2 归一化"""
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    # L2 归一化
    def l2_norm(x):
        norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return x / norm

    X_train_norm = l2_norm(X_train_std)
    X_test_norm = l2_norm(X_test_std)
    return X_train_norm, X_test_norm, scaler


def generate_hyperplanes(n_features: int, n_bits: int, seed: int = 42):
    """生成随机超平面矩阵 W: [n_features, n_bits]"""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal(size=(n_features, n_bits))
    return W


def compute_hash_codes(X, W):
    """
    X: [N, d]
    W: [d, k]
    返回 0/1 hash 矩阵 H: [N, k]
    """
    proj = X @ W  # [N, k]
    H = (proj >= 0).astype(np.uint8)
    return H


def hash_matrix_to_keys(H):
    """
    把 0/1 矩阵 H 转成字符串 key，方便放入字典。
    一行 H[i] -> "010110..." 这种形式。
    """
    return ["".join(row.astype(str)) for row in H]


def build_bucket_index(train_keys, y_train):
    """
    根据 train hash key 构建 bucket:
      bucket_key -> {'indices': [...], 'labels': [...]}
    """
    buckets = {}
    for idx, (k, y) in enumerate(zip(train_keys, y_train)):
        if k not in buckets:
            buckets[k] = {"indices": [], "labels": []}
        buckets[k]["indices"].append(idx)
        buckets[k]["labels"].append(y)
    return buckets


def compute_rhh_reliability_for_test(
    test_keys, y_test, buckets, y_train,
    alpha: float = 1.0,
    beta: float = 2.0
):
    """
    RHH 可靠性定义（监督版，一致性思想）：

    对每个测试样本 i:
      - 找到与其 hash key 相同的训练样本 bucket
      - n_bucket = bucket 中训练样本数量
      - n_same   = 其中标签与 y_test[i] 相同的个数
      - 可靠性 r_i = (n_same + alpha) / (n_bucket + beta)

    若 bucket 为空：
      - 退化为全局标签分布：
          r_i = p_same = 全局中与 y_test[i] 相同标签的比例
    """
    reliability = np.zeros(len(test_keys), dtype=float)

    # 预先统计全局标签分布
    unique, counts = np.unique(y_train, return_counts=True)
    label_count = dict(zip(unique, counts))
    total_train = len(y_train)

    for i, (k, y_true) in enumerate(zip(test_keys, y_test)):
        if k in buckets:
            labels = buckets[k]["labels"]
            n_bucket = len(labels)
            n_same = sum(1 for yy in labels if yy == y_true)
            r_i = (n_same + alpha) / (n_bucket + beta)
        else:
            # 没有落入任何 bucket，用全局比例兜底
            count_same = label_count.get(y_true, 0)
            p_same = (count_same + alpha) / (total_train + beta)
            r_i = p_same
        reliability[i] = r_i

    return reliability


# ===================== 主流程 =====================

def main():
    print("[INFO] 载入 CL 训练集和测试集...")
    X_train, y_train, X_test, y_test, feature_cols = load_cl_data(
        TRAIN_CSV, TEST_CSV, LABEL_COL
    )
    print(f"  - 训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"  - 测试集: X={X_test.shape},  y={y_test.shape}")

    print("[INFO] 标准化 + L2 归一化...")
    X_train_norm, X_test_norm, scaler = standardize_and_l2_normalize(X_train, X_test)
    joblib.dump(scaler, SCALER_PKL)
    print(f"  - scaler 已保存到: {SCALER_PKL}")

    print("[INFO] 生成随机超平面...")
    W = generate_hyperplanes(
        n_features=X_train_norm.shape[1],
        n_bits=N_BITS,
        seed=RANDOM_SEED
    )
    np.save(HYPERPLANES_NPY, W)
    print(f"  - hyperplanes 形状: {W.shape}, 已保存到: {HYPERPLANES_NPY}")

    print("[INFO] 计算训练集和测试集的 hash code...")
    H_train = compute_hash_codes(X_train_norm, W)
    H_test = compute_hash_codes(X_test_norm, W)

    train_keys = hash_matrix_to_keys(H_train)
    test_keys = hash_matrix_to_keys(H_test)

    print("[INFO] 构建 bucket 索引...")
    buckets = build_bucket_index(train_keys, y_train)
    print(f"  - bucket 数量: {len(buckets)}")

    print("[INFO] 计算测试集的 RHH 可靠性分数...")
    reliability = compute_rhh_reliability_for_test(
        test_keys, y_test, buckets, y_train,
        alpha=1.0, beta=2.0
    )

    print(f"[INFO] 可靠性分数范围: min={reliability.min():.4f}, max={reliability.max():.4f}")
    print(f"[INFO] 可靠性分数均值: {reliability.mean():.4f}")

    # 保存 npy
    np.save(RELIAB_NPY, reliability)
    print(f"[INFO] 已保存 numpy 结果到: {RELIAB_NPY}")

    # 保存 csv（方便和 KDE / 其他方法对齐）
    df_out = pd.DataFrame({
        "rhh_reliability_cl": reliability,
        LABEL_COL: y_test
    })
    df_out.to_csv(RELIAB_CSV, index=False)
    print(f"[INFO] 已保存 csv 结果到: {RELIAB_CSV}")


if __name__ == "__main__":
    main()
