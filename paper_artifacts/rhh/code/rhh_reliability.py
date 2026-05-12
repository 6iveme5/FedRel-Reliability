import numpy as np
from typing import Tuple, Optional, Dict

def sign_hash(embeds: np.ndarray, hyperplanes: np.ndarray) -> np.ndarray:
    """
    embeds: [N, D]
    hyperplanes: [T, B, D]  T=表数, B=每表超平面数
    return: bit-signatures [N, T, B] (bool)
    """
    # (N, D) · (T, B, D)^T -> (N, T, B)
    proj = np.einsum("nd,tbd->ntb", embeds, hyperplanes)
    return proj >= 0.0  # True/False

def hamming_equal_count(q_bits: np.ndarray, db_bits: np.ndarray) -> np.ndarray:
    """
    q_bits: [T, B], db_bits: [N, T, B]
    return: [N] 每个库样本与查询在所有表的逐表“碰撞位数和”
    先逐表比较相等，然后对 B 累加，再对 T 累加。
    """
    eq = (db_bits == q_bits)  # [N, T, B]
    return eq.sum(axis=(1, 2))

def lsh_density_score(
    query_bits: np.ndarray,
    db_bits: np.ndarray,
    topk: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """
    以“碰撞位数”作为相似度代理，按碰撞位数排序取 topk，返回：
    - scores: 归一化后的密度/相似度分（越大越“靠近分布中心”）
    - raw:    原始碰撞计数
    """
    N = db_bits.shape[0]
    raw = np.empty((query_bits.shape[0],), dtype=np.float32)
    scores = np.empty_like(raw)

    # 预先展开为 [N, T, B] 便于广播
    for i, q in enumerate(query_bits):
        cnt = hamming_equal_count(q, db_bits)           # [N]
        idx = np.argpartition(-cnt, kth=min(topk, N-1))[:topk]
        # 用 topk 平均做一个稳健的局部密度代理
        raw_i = float(cnt[idx].mean()) if topk > 0 else float(cnt.mean())
        raw[i] = raw_i

    # 0-1 归一化到 [0, 1]
    lo, hi = float(raw.min()), float(raw.max())
    if hi > lo:
        scores = (raw - lo) / (hi - lo)
    else:
        scores = np.zeros_like(raw)

    return scores, raw

def bucket_count_score(
    query_bits: np.ndarray,
    db_bits: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    更快的桶计数版本：在每张表上，把 [B] 位签名视为 base-2 的桶索引，
    统计 query 所在桶的样本数并在 T 表上求和作为“局部密度”。
    """
    T, B = query_bits.shape[1], query_bits.shape[2]
    # 预计算库样本的每表桶索引 [N, T]
    base = (1 << np.arange(B-1, -1, -1)).astype(np.uint32)
    db_idx = (db_bits.astype(np.uint32) * base).sum(axis=2)  # [N, T]

    # 为每张表构建直方计数
    counts_per_table: Dict[int, np.ndarray] = {}
    for t in range(T):
        max_bucket = (1 << B)
        hist = np.zeros((max_bucket,), dtype=np.uint32)
        idx_t = db_idx[:, t]
        np.add.at(hist, idx_t, 1)
        counts_per_table[t] = hist

    # 查询计数
    q_idx = (query_bits.astype(np.uint32) * base).sum(axis=2)  # [Q, T]
    raw = np.array([sum(counts_per_table[t][q_idx[i, t]] for t in range(T))
                    for i in range(q_idx.shape[0])], dtype=np.float32)

    # 0-1 归一化
    lo, hi = float(raw.min()), float(raw.max())
    scores = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
    return scores, raw

def rhh_reliability(
    embeds_train: np.ndarray,
    embeds_eval: np.ndarray,
    hyperplanes: np.ndarray,
    mode: str = "lsh_density",
    topk: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算 RHH/LSH 可靠性分。
    mode:
      - "lsh_density": 通过碰撞计数→取 topk 平均→归一化
      - "bucket_count": 每表桶计数累加→归一化（速度更快）
    返回: (scores, raw_values)
    """
    train_bits = sign_hash(embeds_train, hyperplanes)   # [N, T, B]
    eval_bits  = sign_hash(embeds_eval,  hyperplanes)   # [M, T, B]

    if mode == "bucket_count":
        return bucket_count_score(eval_bits, train_bits)
    else:
        return lsh_density_score(eval_bits, train_bits, topk=topk)
