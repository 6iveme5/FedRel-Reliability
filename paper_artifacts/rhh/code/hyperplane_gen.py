import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from concurrent.futures import ThreadPoolExecutor

# ==== 自动路径 ====
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
FLDATA_DIR = os.path.join(os.path.dirname(CURRENT_DIR), 'Data', 'FLData')
CLDATA_DIR = os.path.join(os.path.dirname(CURRENT_DIR), 'Data', 'CLData')
VAL_PATH = os.path.join(CLDATA_DIR, 'valData_cleaned.csv')

COMM_ROUNDS = 5
LOCAL_EPOCHS = 50
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

feature_cols = [
    'patientGender', 'patientAge', 'glasgowScale', 'hematocrit', 'hemoglobin',
    'leucocitos', 'lymphocytes', 'urea', 'creatinine', 'platelets', 'diuresis',
    'SBP', 'DBP', 'glasgowScale_missing'
]
target_col = 'outcomeType'

train_files = [
    "2ª_MOSSORÓ.csv", "5ª_SANTA_CRUZ.csv", "7ª_METROPOLITANA.csv", "4ª_CAICÓ.csv",
    "3ª_JOÃO_CAMARA.csv", "8ª_AÇU.csv", "1ª_SÃO_JOSÉ_DE_MIPIBU.csv", "6ª_PAU_DOS_FERROS.csv"
]
client_csvs = [f for f in train_files if os.path.exists(os.path.join(FLDATA_DIR, f))]
print(f"用于训练的客户端数据文件：\n{client_csvs}")

# ==== 读取与预处理函数 ====

from typing import Dict, List, Tuple, Literal

ScaleMode = Literal["global", "local"]

def _read_csv_select_cols(path: str, feature_cols: List[str], target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    """读取单个CSV，选取所需列；将非数值列转为数值（无法转换的置 NaN），再做缺失处理。"""
    df = pd.read_csv(path)
    # 若缺列，先补空列（NaN），避免因各文件列不齐而报错
    for c in feature_cols + [target_col]:
        if c not in df.columns:
            df[c] = np.nan

    X_df = df[feature_cols].copy()

    # 尝试将所有特征列转为数值；无法转换的置 NaN
    for c in feature_cols:
        X_df[c] = pd.to_numeric(X_df[c], errors="coerce")

    # 缺失值用列中位数填充（稳妥简单）
    medians = X_df.median(numeric_only=True)
    X_df = X_df.fillna(medians)

    # 目标列
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)

    return X_df, y


def _l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """对每一行做 L2 归一化。"""
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    norm = np.maximum(norm, eps)
    return X / norm


def load_fl_clients_and_val(
    fldir: str,
    client_files: List[str],
    val_path: str,
    feature_cols: List[str],
    target_col: str,
    scale_mode: ScaleMode = "global",
    l2_normalize: bool = True,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Tuple[np.ndarray, np.ndarray]]:
    """
    返回：
      clients = { client_name: (X, y) }  # 预处理后的特征与标签
      (X_val, y_val)
    """
    # 读取所有客户端原始数据帧
    raw_X_list, y_list, names = [], [], []
    for fname in client_files:
        fpath = os.path.join(fldir, fname)
        if not os.path.exists(fpath):
            continue
        X_df, y = _read_csv_select_cols(fpath, feature_cols, target_col)
        raw_X_list.append(X_df.values.astype(np.float32))
        y_list.append(y.values.astype(np.int64))
        names.append(os.path.splitext(fname)[0])

    if len(raw_X_list) == 0:
        raise FileNotFoundError("未找到任何客户端CSV，请检查路径与文件名。")

    # 根据模式拟合并变换
    clients: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    if scale_mode == "global":
        # 合并拟合一个全局 StandardScaler
        scaler = StandardScaler()
        X_all = np.concatenate(raw_X_list, axis=0)
        scaler.fit(X_all)

        for name, X_raw, y in zip(names, raw_X_list, y_list):
            X = scaler.transform(X_raw)
            if l2_normalize:
                X = _l2_normalize_rows(X)
            clients[name] = (X.astype(np.float32), y)

        # 验证集使用同一个 scaler
        Xv_df, yv = _read_csv_select_cols(val_path, feature_cols, target_col)
        Xv = scaler.transform(Xv_df.values.astype(np.float32))
        if l2_normalize:
            Xv = _l2_normalize_rows(Xv)
        X_val, y_val = Xv.astype(np.float32), yv.values.astype(np.int64)

    elif scale_mode == "local":
        # 每个客户端单独拟合自己的 StandardScaler
        for name, X_raw, y in zip(names, raw_X_list, y_list):
            scaler_k = StandardScaler()
            X = scaler_k.fit_transform(X_raw)
            if l2_normalize:
                X = _l2_normalize_rows(X)
            clients[name] = (X.astype(np.float32), y)

        # 验证集单独拟合一个 scaler（集中式验证集）
        Xv_df, yv = _read_csv_select_cols(val_path, feature_cols, target_col)
        scaler_val = StandardScaler()
        Xv = scaler_val.fit_transform(Xv_df.values.astype(np.float32))
        if l2_normalize:
            Xv = _l2_normalize_rows(Xv)
        X_val, y_val = Xv.astype(np.float32), yv.values.astype(np.int64)

    else:
        raise ValueError("scale_mode 只支持 'global' 或 'local'。")

    # 打印基本信息
    total = sum(len(y) for y in y_list)
    print(f"[INFO] 客户端数量: {len(clients)}，总样本数: {total}。scale_mode={scale_mode}, l2_normalize={l2_normalize}")
    for name, (X, y) in clients.items():
        print(f"  - {name}: X={X.shape}, y={y.shape}, 正类比例={y.mean():.4f}")
    print(f"[INFO] 验证集: X={X_val.shape}, y={y_val.shape}, 正类比例={y_val.mean():.4f}")

    return clients, (X_val, y_val)


# ==== 实际调用 ====
SCALE_MODE = "global"  # 可改为 "local"
L2_NORMALIZE = True

clients, (X_val, y_val) = load_fl_clients_and_val(
    fldir=FLDATA_DIR,
    client_files=client_csvs,
    val_path=VAL_PATH,
    feature_cols=feature_cols,
    target_col=target_col,
    scale_mode=SCALE_MODE,
    l2_normalize=L2_NORMALIZE,
)


# ==== RHH 超平面哈希：生成与保存 ====

import os
import numpy as np

# 配置
BITS = 256                  # 哈希位数，可改 128/256/512
SEED_RHH = SEED            # 复用你上面设置的随机种子，保证可复现
SAVE_CSV = False           # 如需可读的CSV（体积大），改为 True

# 保存目录：当前脚本目录下
RHH_DIR = os.path.join(CURRENT_DIR, "RHH_Hashes")
os.makedirs(RHH_DIR, exist_ok=True)

# 取特征维度 d（所有客户端一致）
any_client = next(iter(clients.values()))
d = any_client[0].shape[1]

# 生成全局随机超平面 W：[BITS, d]
rng = np.random.default_rng(SEED_RHH)
W = rng.standard_normal(size=(BITS, d), dtype=np.float64)  # 用 float64 生成更稳，再与 X 相乘

# 保存 W（后续新样本需要用同一个 W 来哈希）
W_path = os.path.join(RHH_DIR, f"RHH_W_b{BITS}_seed{SEED_RHH}.npy")
np.save(W_path, W.astype(np.float32))
print(f"[RHH] 已保存超平面矩阵 W -> {W_path}  形状={W.shape}")

def simhash_bool(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    X: [n, d]  (建议已做 z-score 与按行 L2 归一化)
    W: [BITS, d]
    返回布尔哈希矩阵：[n, BITS]，True/False 表示该位是否为1
    """
    # (X @ W.T) >= 0  -> True/False
    # 注意：W 用 float32 即可；若 X 是 float32，矩阵乘速度更快
    logits = X @ W.T.astype(X.dtype, copy=False)
    return (logits >= 0)

def pack_bits(B_bool: np.ndarray) -> np.ndarray:
    """
    把布尔矩阵逐行打包为字节，节省空间。
    例如 BITS=256 -> 每行 32 字节。
    """
    return np.packbits(B_bool, axis=1, bitorder='little')

# 为每个客户端生成并保存哈希
for client_name, (Xc, yc) in clients.items():
    # 1) 计算布尔哈希：[n, BITS]
    B_bool = simhash_bool(Xc, W)

    # 2) 压缩打包为字节矩阵（更省空间）
    B_packed = pack_bits(B_bool)  # [n, ceil(BITS/8)]

    # 3) 保存为 npz（含元数据），后续可快速加载
    npz_path = os.path.join(RHH_DIR, f"RHH_{client_name}_b{BITS}.npz")
    np.savez_compressed(
        npz_path,
        hash_packed=B_packed,
        n_bits=BITS,
        n_samples=B_bool.shape[0],
        bitorder="little",
        client=client_name,
        seed=SEED_RHH,
    )
    print(f"[RHH] 已保存 {client_name} 的哈希 -> {npz_path}  形状(B_bool)={B_bool.shape}  打包后={B_packed.shape}")

    # （可选）保存可读CSV（体积较大，不建议在大数据上使用）
    if SAVE_CSV:
        csv_bits = B_bool.astype(np.uint8)
        csv_path = os.path.join(RHH_DIR, f"RHH_{client_name}_b{BITS}.csv")
        np.savetxt(csv_path, csv_bits, fmt="%d", delimiter=",")
        print(f"[RHH] 已保存 {client_name} 的可读CSV -> {csv_path}")

# ==== 附：加载与解包工具（后续计算相似度/海明距离时用） ====

def load_hash_npz(npz_path: str) -> dict:
    data = np.load(npz_path)
    return {
        "hash_packed": data["hash_packed"],
        "n_bits": int(data["n_bits"]),
        "n_samples": int(data["n_samples"]),
        "bitorder": str(data["bitorder"]),
        "client": str(data["client"]),
        "seed": int(data["seed"]),
    }

def unpack_bits(hash_packed: np.ndarray, n_bits: int, bitorder: str = "little") -> np.ndarray:
    """
    把 packbits 后的字节矩阵还原为 [n, n_bits] 的 0/1 矩阵（uint8）。
    """
    B = np.unpackbits(hash_packed, axis=1, bitorder=bitorder)
    if B.shape[1] > n_bits:  # 去掉多余填充位
        B = B[:, :n_bits]
    return B

# 示例：如何加载某个客户端的哈希，并还原回 0/1 矩阵
# sample_client = next(iter(clients.keys()))
# path = os.path.join(RHH_DIR, f"RHH_{sample_client}_b{BITS}.npz")
# meta = load_hash_npz(path)
# B_bits = unpack_bits(meta["hash_packed"], meta["n_bits"], meta["bitorder"])  # [n, BITS]，0/1
# print(sample_client, B_bits.shape)

# ==== FLOPs 与通信开销统计/估算 ====

# ===== RHH 总开销统计（与 GMM 汇总格式相似） =====

def _bytes_to_human(n: int) -> str:
    for unit in ["B","KB","MB","GB","TB"]:
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PB"

NUM_CLIENTS = len(clients)
TOTAL_TRAIN_SAMPLES = sum(X.shape[0] for (X, y) in clients.values())
HASH_BYTES_PER_SAMPLE = (BITS + 7) // 8  # ceil(BITS/8)
BYTES_PER_FLOAT = 4

# —— 浮点运算量（FLOPs）——
# 1) 训练集生成哈希：X @ W.T（每元素乘加 ≈ 2 FLOPs）
FLOPS_HASH_TRAIN = 2 * TOTAL_TRAIN_SAMPLES * d * BITS

# 2) 服务器为验证/测试样本生成哈希
NUM_QUERIES = int(X_val.shape[0])  # 你也可以改成测试集大小
FLOPS_HASH_QUERY_SERVER = 2 * NUM_QUERIES * d * BITS

# 3) 客户端位运算（非浮点）：对每个待测样本，与本地训练哈希计算海明距离
#    估计为 XOR+popcount 的位操作数（仅统计位操作，非 FLOPs）
BITOPS_QUERY_CLIENTS = NUM_QUERIES * sum(X.shape[0] for (X, y) in clients.values()) * BITS

TOTAL_FLOPS = FLOPS_HASH_TRAIN + FLOPS_HASH_QUERY_SERVER  # 仅统计浮点部分

# —— 通信量（估算）——
# 方案B：每次查询下行发送 1 个哈希（BITS 位）到每个客户端，上行每客户端回 1 个 float 分数
DOWN_PER_QUERY = NUM_CLIENTS * HASH_BYTES_PER_SAMPLE
UP_PER_QUERY = NUM_CLIENTS * BYTES_PER_FLOAT
TOTAL_COMM_BYTES_THEORETICAL = (DOWN_PER_QUERY + UP_PER_QUERY) * NUM_QUERIES

# 可选的一次性广播（仅估算，不计入 TOTAL_COMM_BYTES_THEORETICAL）：
#   1) 广播 W 矩阵
BROADCAST_W_BYTES = NUM_CLIENTS * (BITS * d * BYTES_PER_FLOAT)
#   2) 若客户端本地重建 W，则仅需广播随机种子
BROADCAST_SEED_BYTES = NUM_CLIENTS * 4

# —— 本次脚本的实测通信量（若没有实际网络发送，则为 0）——
MEASURED_COMM_BYTES = 0

print("\n====== 总通信开销（RHH，估算） ======")
print(f"每次查询下行（哈希）: {_bytes_to_human(DOWN_PER_QUERY)}")
print(f"每次查询上行（分数）: {_bytes_to_human(UP_PER_QUERY)}")
print(f"总通信量（全部 {NUM_QUERIES} 个查询，上传+下载）: "
      f"{_bytes_to_human(TOTAL_COMM_BYTES_THEORETICAL)}")
print(f"（可选）一次性广播 W: {_bytes_to_human(BROADCAST_W_BYTES)}；"
      f"或仅广播种子: {_bytes_to_human(BROADCAST_SEED_BYTES)}")
print(f"本次运行实测通信量: {_bytes_to_human(MEASURED_COMM_BYTES)}  （未发生实际传输则为 0）")

print(f"\n====== 总计算开销（RHH） ======")
print(f"训练集哈希生成 FLOPs: {FLOPS_HASH_TRAIN:.2e}")
print(f"服务器查询样本哈希 FLOPs: {FLOPS_HASH_QUERY_SERVER:.2e}")
print(f"客户端位运算量（海明距离，非浮点）: {BITOPS_QUERY_CLIENTS:.2e} bit-ops")
print(f"总估算浮点运算量（FLOPs，仅浮点部分）: {TOTAL_FLOPS:.2e}")

# （可选）给出与哈希相关的保存信息
print(f"\nRHH 哈希与超平面文件目录: {RHH_DIR}")
print(f"W 文件: {W_path}")
print("（说明：若没有产生数据传输，则通信开销视为 0；以上通信量为估算，用于与 GMM 结果对比。）")

# ==== CL-RHH：集中式训练集 + 验证集评分 与（可选）KDE 对齐评估 ====

import time
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score

OUT_DIR = Path(os.path.join(CURRENT_DIR, "CL_RHH", "shared"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_SCORE_CSV = OUT_DIR / f"cl_rhh_scores_b{BITS}.csv"
OUT_METRICS_TXT = OUT_DIR / f"cl_rhh_metrics_b{BITS}.txt"

# 如需与 KDE 对齐评估，把路径指向你的 KDE 评分 CSV（列名包含 reliability_kde 或类似）
KDE_CSV = None  # 例如：Path("groundtruth/kde_val_scores.csv")

def bool01_to_pm1(B_bool: np.ndarray) -> np.ndarray:
    """把 {False, True} 转为 {-1, +1}（int8 即可），便于用点积得到匹配位数。"""
    return (B_bool.astype(np.int8) * 2) - 1  # True->+1, False->-1

def batch_topk_mean_equal_counts(
    Q_pm1: np.ndarray,    # [M, BITS]，{-1,+1}
    DB_pm1: np.ndarray,   # [N, BITS]，{-1,+1}
    bits: int,
    topk: int = 50,
    batch: int = 1024
) -> np.ndarray:
    """
    用点积快速得到等位计数：equal_count = (BITS + dot(q, x)) / 2
    对每个 q 取与库中样本的 equal_count 前 topk 的平均，作为局部密度代理。
    返回未归一化的 raw 分数（等位计数的 topk 均值）。
    """
    N = DB_pm1.shape[0]
    raw = np.empty((Q_pm1.shape[0],), dtype=np.float32)
    t0 = time.time()
    for s in range(0, Q_pm1.shape[0], batch):
        e = min(s + batch, Q_pm1.shape[0])
        # (bs, B) @ (B, N) -> (bs, N)
        sims = Q_pm1[s:e].astype(np.int32) @ DB_pm1.T.astype(np.int32)
        eq = (bits + sims) // 2  # 等位计数
        # 取前 topk 均值（不完整排序更快）
        k = min(topk, N)
        idx = np.argpartition(eq, -k, axis=1)[:, -k:]
        # 按行聚合
        topk_mean = eq[np.arange(eq.shape[0])[:, None], idx].mean(axis=1).astype(np.float32)
        raw[s:e] = topk_mean
    print(f"[CL-RHH] equal_count + top{k} 均值完成，用时 {time.time()-t0:.3f}s")
    return raw

# 1) 集中式训练集 = 所有客户端拼接
X_train_cl = np.concatenate([X for (X, y) in clients.values()], axis=0)

# 2) 计算集中式哈希（沿用你已生成的同一个 W）
B_train_bool = simhash_bool(X_train_cl, W)   # [N, BITS] 布尔
B_val_bool   = simhash_bool(X_val,      W)   # [M, BITS] 布尔

# 3) 转为 {-1,+1}，便于用矩阵乘法做批量相似度
DB_pm1 = bool01_to_pm1(B_train_bool)   # [N, BITS]
Q_pm1  = bool01_to_pm1(B_val_bool)     # [M, BITS]

# 4) 计算 raw 分数（等位计数的 topk 均值），再做 0-1 归一化作为 RHH 可靠性分
TOPK = 50
raw_eq_mean = batch_topk_mean_equal_counts(Q_pm1, DB_pm1, bits=BITS, topk=TOPK, batch=1024)

lo, hi = float(raw_eq_mean.min()), float(raw_eq_mean.max())
scores = (raw_eq_mean - lo) / (hi - lo) if hi > lo else np.zeros_like(raw_eq_mean)

# 5) （可选）与 KDE 分数做对齐评估
metrics_lines = []
if KDE_CSV is not None:
    kde_df = pd.read_csv(KDE_CSV)
    kde_col = None
    for c in ["reliability_kde", "reliability_kde_rank01", "kde", "score"]:
        if c in kde_df.columns:
            kde_col = c
            break
    if kde_col is None:
        raise ValueError("KDE_CSV 未找到 KDE 分数列")

    # 对齐长度
    L = min(len(scores), len(kde_df))
    kde = kde_df[kde_col].to_numpy()[:L].astype(np.float32)
    pred = scores[:L].astype(np.float32)

    sp = spearmanr(pred, kde).correlation
    pr = pearsonr(pred, kde)[0]
    mae = mean_absolute_error(kde, pred)
    r2  = r2_score(kde, pred)
    line = f"[CL-RHH b{BITS} top{TOPK}] Spearman={sp:.4f}, Pearson={pr:.4f}, MAE={mae:.6f}, R2={r2:.4f}"
    metrics_lines.append(line)
    print(line)

# 6) 保存每个样本的 CL-RHH 分数与元数据
out_df = pd.DataFrame({
    "rhh_score": scores,
    "rhh_raw_equal_topk_mean": raw_eq_mean,
    "bits": BITS,
    "topk": TOPK,
    "scale_mode": SCALE_MODE,
    "l2_normalize": L2_NORMALIZE,
})
out_df.to_csv(OUT_SCORE_CSV, index=False)
print(f"[Saved] CL-RHH 分数 -> {OUT_SCORE_CSV}")

with open(OUT_METRICS_TXT, "w", encoding="utf-8") as f:
    if metrics_lines:
        for ln in metrics_lines:
            f.write(ln + "\n")
    else:
        f.write("未提供 KDE，对齐评估略过，仅导出 CL-RHH 分数。\n")
print(f"[Saved] 评估指标 -> {OUT_METRICS_TXT}")

# ==== 保存验证集特征，供 FL-RHH 聚合脚本使用 ====
import numpy as np
import os

SAVE_DIR = os.path.join(CURRENT_DIR, "CL_RHH", "shared")
os.makedirs(SAVE_DIR, exist_ok=True)
np.save(os.path.join(SAVE_DIR, "X_val_after_scale_l2.npy"), X_val.astype(np.float32))
print(f"[Saved] 验证集特征 -> {SAVE_DIR}/X_val_after_scale_l2.npy")