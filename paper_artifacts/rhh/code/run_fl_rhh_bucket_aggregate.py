# FL_RHH/run_fl_rhh_bucket_aggregate.py
import os, time, glob
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score

# ===== 基本路径与参数 =====
BASE_DIR = Path(__file__).resolve().parent
RHH_DIR  = BASE_DIR / "RHH_Hashes"
CL_DIR   = BASE_DIR / "CL_RHH" / "shared"
OUT_DIR  = BASE_DIR / "FL_RHH_results" / "shared"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 你的超平面与位数
BITS     = 256
W_PATH   = RHH_DIR / f"RHH_W_b{BITS}_seed42.npy"   # 如 seed 不同，请改文件名

# 将 BITS 拆成 T × B（每表 B 位，桶数 2^B；B 不宜过大）
T        = 16   # 表数
B        = 16   # 每表位数（建议 8~16 之间）
assert (T * B) == BITS, f"T x B 必须等于 BITS，当前 {T}x{B} != {BITS}"

# 验证集特征（与 hyperplane_gen.py 同标准化与 L2 归一化）
VAL_X_NPY = BASE_DIR / "CL_RHH" / "shared" / "X_val_after_scale_l2.npy"
if not VAL_X_NPY.exists():
    raise FileNotFoundError(
        "缺少验证集特征：CL_RHH/shared/X_val_after_scale_l2.npy。\n"
        "请在 hyperplane_gen.py 末尾保存：\n"
        "np.save(os.path.join(CURRENT_DIR, 'CL_RHH','shared','X_val_after_scale_l2.npy'), X_val.astype(np.float32))"
    )

# CL-RHH 分数（用于对齐评估）
CL_SCORE_CSV = CL_DIR / f"cl_rhh_scores_b{BITS}.csv"
if not CL_SCORE_CSV.exists():
    raise FileNotFoundError(f"未找到 {CL_SCORE_CSV}，请先运行 CL_RHH 生成该文件。")

# FL-RHH 结果 npz（增加时间、计算量和通信量）
OUT_NPZ = OUT_DIR / f"RHH_GLOBAL_TEST_SCORES_FL_b{BITS}_T{T}_B{B}.npz"

# ===== 工具函数 =====
def load_client_npz_robust(p: str, expect_bits: int):
    d = np.load(p, allow_pickle=False)
    keys = set(d.files)

    # 先拿 n_bits
    if "n_bits" in keys:
        n_bits = int(d["n_bits"])
    elif "BITS" in keys:
        n_bits = int(d["BITS"])
    else:
        # 若后面用 packed 才能推断
        n_bits = None

    # 尝试优先读取打包后的字节阵
    hash_packed = None
    for k in ["hash_packed", "packed", "B_packed", "hashBytes"]:
        if k in keys:
            hash_packed = d[k]
            break

    # 读取样本数（可能用 n_train 存）
    n_samples = None
    for k in ["n_samples", "n_train"]:
        if k in keys:
            try:
                n_samples = int(d[k])
            except Exception:
                pass

    bitorder = "little" if "bitorder" not in keys else str(d["bitorder"])
    client = str(d["client"]) if "client" in keys else Path(p).stem
    seed = int(d["seed"]) if "seed" in keys else -1

    if hash_packed is not None:
        # 若 packed 是 1D，需要按 bytes_per_row 复原成 [N, bytes]
        if n_bits is None:
            # 如果没写 n_bits，就用期望位数
            n_bits = expect_bits
        bpr = (n_bits + 7) // 8  # bytes per row

        if hash_packed.ndim == 1:
            if n_samples is None:
                # 由长度反推 N
                if hash_packed.size % bpr != 0:
                    raise ValueError(f"{Path(p).name}: 无法由 1D packed 推断行数（len={hash_packed.size}, bpr={bpr}）")
                n_samples = hash_packed.size // bpr
            hash_packed = hash_packed.reshape(int(n_samples), bpr)
        elif hash_packed.ndim == 2:
            # 已是 [N, bytes]，直接用
            if n_samples is None:
                n_samples = hash_packed.shape[0]
        else:
            raise ValueError(f"{Path(p).name}: 不支持的 packed 维度 {hash_packed.ndim}")

    else:
        # 没有 packed，则找未打包的比特矩阵
        Bmat = None
        for k in ["bits", "B_bool", "hash_bits", "hash", "arr_0"]:
            if k in keys:
                Bmat = d[k]
                break
        if Bmat is None:
            raise KeyError(f"{Path(p).name} 未找到可识别的哈希矩阵，已有键：{sorted(keys)}")

        # 统一成 0/1 uint8
        if Bmat.dtype == np.bool_:
            Bmat = Bmat.astype(np.uint8)
        elif Bmat.dtype != np.uint8:
            Bmat = (Bmat > 0).astype(np.uint8)

        # 拟定 n_bits
        if n_bits is None:
            n_bits = expect_bits

        # 形状修复：把 1D/转置/扁平化的情况都还原为 [N, n_bits]
        if Bmat.ndim == 1:
            if n_samples is None:
                if Bmat.size % n_bits != 0:
                    raise ValueError(f"{Path(p).name}: 无法由 1D bits 推断行数（len={Bmat.size}, n_bits={n_bits}）")
                n_samples = Bmat.size // n_bits
            Bmat = Bmat.reshape(int(n_samples), n_bits)
        elif Bmat.ndim == 2:
            # 如果是 [n_bits, N] 也转成 [N, n_bits]
            if Bmat.shape[1] == n_bits:
                pass
            elif Bmat.shape[0] == n_bits:
                Bmat = Bmat.T
            else:
                # 再尝试用 n_samples 修复
                if n_samples is not None and Bmat.size == n_samples * n_bits:
                    Bmat = Bmat.reshape(int(n_samples), n_bits)
                else:
                    raise ValueError(f"{Path(p).name}: 2D bits 形状不匹配，shape={Bmat.shape}, n_bits={n_bits}")
        else:
            raise ValueError(f"{Path(p).name}: 不支持的 bits 维度 {Bmat.ndim}")

        # 打包成 packed bytes
        hash_packed = np.packbits(Bmat, axis=1, bitorder="little")

    # 最终一致性检查
    if n_bits != expect_bits:
        raise ValueError(f"{Path(p).name}: 位数不匹配，文件={n_bits}, 期望={expect_bits}")
    if hash_packed.ndim != 2:
        raise ValueError(f"{Path(p).name}: packed 结果必须是二维，当前 {hash_packed.ndim}D")

    if n_samples is None:
        n_samples = hash_packed.shape[0]

    return {
        "path": p,
        "hash_packed": hash_packed,
        "n_bits": int(n_bits),
        "n_samples": int(n_samples),
        "bitorder": bitorder,
        "client": client,
        "seed": seed,
    }


def unpack_bits(hash_packed: np.ndarray, n_bits: int, bitorder: str = "little") -> np.ndarray:
    Bm = np.unpackbits(hash_packed, axis=1, bitorder=bitorder)
    if Bm.shape[1] > n_bits:
        Bm = Bm[:, :n_bits]
    return Bm  # [N, n_bits] uint8 (0/1)


def reshape_bits_to_tables(Bm: np.ndarray, T: int, B: int) -> np.ndarray:
    """把 [N, BITS] 变为 [N, T, B]；按列顺序依次分表。"""
    N, bits = Bm.shape
    assert bits == (T * B)
    return Bm.reshape(N, T, B)


def simhash_tables_bool(X: np.ndarray, W_tbl: np.ndarray) -> np.ndarray:
    """
    X: [M, d]
    W_tbl: [T, B, d]
    return: [M, T, B] 的布尔签名
    """
    # 逐表矩阵乘法：(M, d) @ (d, B) -> (M, B) 再堆叠 T 次
    outs = []
    for t in range(W_tbl.shape[0]):
        logits = X @ W_tbl[t].T.astype(X.dtype, copy=False)
        outs.append((logits >= 0))
    return np.stack(outs, axis=1)  # [M, T, B]


# ===== 脚本全流程计时开始 =====
t_global_start = time.time()

# ===== 读取客户端哈希并聚合桶计数 =====
def has_hash_keys(npz_path: str) -> bool:
    """
    只保留真正包含哈希矩阵的文件：
    - 必须有 expected 中的某个键
    - 且该键对应的数组维度 >= 1（过滤掉 0 维标量，如测试结果 npz）
    """
    try:
        d = np.load(npz_path, allow_pickle=False)
        keys = set(d.files)
        expected = {"hash_packed", "packed", "B_packed", "hashBytes",
                    "bits", "B_bool", "hash_bits", "hash", "arr_0"}
        for k in expected & keys:
            arr = d[k]
            if getattr(arr, "ndim", 0) >= 1:
                return True
        return False
    except Exception:
        return False

all_npz = sorted(glob.glob(str(RHH_DIR / "RHH_*_b*.npz")))
valid_npz = [p for p in all_npz if has_hash_keys(p)]
skipped_npz = [p for p in all_npz if p not in valid_npz]

if not valid_npz:
    raise RuntimeError("未找到包含哈希矩阵的客户端 .npz，请确认 RHH_Hashes 目录。")

if skipped_npz:
    print("[WARN] 已跳过以下非哈希 npz（如测试分数文件）:")
    for p in skipped_npz:
        print("       -", Path(p).name)

# 用兼容加载器读取（会统一成 hash_packed 等字段）
meta_list = [load_client_npz_robust(p, expect_bits=BITS) for p in valid_npz]
n_bits = meta_list[0]["n_bits"]
assert n_bits == BITS, f"位数不一致：{n_bits} vs {BITS}"

# 统计训练样本总数和客户端数量（用于计算量估算和通信量 per client）
n_clients = len(meta_list)
N_train_total = int(sum(m["n_samples"] for m in meta_list))
print(f"[FL-RHH] 客户端数量 = {n_clients}, 全局训练样本数 = {N_train_total}")

# ===== 通信开销：客户端上传哈希 npz 的总大小 =====
comm_bytes_total = 0
for p in valid_npz:
    comm_bytes_total += os.path.getsize(p)
comm_kb_total = comm_bytes_total / 1024.0
comm_kb_per_client = comm_kb_total / n_clients
print(f"[FL-RHH] 估算通信量: 总计 {comm_kb_total:.2f} KB, "
      f"平均每客户端 {comm_kb_per_client:.2f} KB")

# 每表桶索引权重（高位在前）
base = (1 << np.arange(B-1, -1, -1)).astype(np.uint32)
max_bucket = (1 << B)  # 每表桶数（例如 B=16 -> 65536）

def per_client_bucket_hists(hash_packed: np.ndarray) -> np.ndarray:
    """
    输入：packbits 后的 [N, ceil(BITS/8)]。
    输出：每表直方计数 [T, 2^B]。
    """
    bits01 = unpack_bits(hash_packed, BITS, "little").astype(np.uint32)  # [N, BITS]
    bits_tbl = reshape_bits_to_tables(bits01, T, B)                      # [N, T, B]
    # 计算每表桶索引 [N, T]
    idx_tbl = (bits_tbl * base).sum(axis=2)
    hists = np.zeros((T, max_bucket), dtype=np.uint32)
    for t in range(T):
        idx_t = idx_tbl[:, t]
        np.add.at(hists[t], idx_t, 1)
    return hists  # [T, 2^B]

t0 = time.time()
GLOBAL_HISTS = np.zeros((T, max_bucket), dtype=np.uint32)
for m in meta_list:
    GLOBAL_HISTS += per_client_bucket_hists(m["hash_packed"])
print(f"[FL-RHH] 预聚合全局桶计数完成：形状={GLOBAL_HISTS.shape}，用时 {time.time()-t0:.3f}s")
# GLOBAL_HISTS[t, bucket] 就是表 t 的该桶内全局样本数

# ===== 查询侧：对验证集哈希并取各表桶计数求和 =====
# 读取超平面并重排为 [T, B, d]
W_flat = np.load(W_PATH).astype(np.float32)    # [BITS, d]
assert W_flat.shape[0] == BITS, f"W 行数应为 BITS={BITS}，实际 {W_flat.shape[0]}"
W_tbl = W_flat.reshape(T, B, W_flat.shape[1])  # [T, B, d]

# 读取验证集特征并哈希
X_val = np.load(VAL_X_NPY).astype(np.float32)  # [M, d]
N_val = X_val.shape[0]
d = X_val.shape[1]

B_val_tbl = simhash_tables_bool(X_val, W_tbl)  # [M, T, B]
q_idx_tbl = (B_val_tbl.astype(np.uint32) * base).sum(axis=2)  # [M, T]

# 从全局直方取计数并在 T 表上求和 => 原始“局部密度代理”
raw = np.array(
    [GLOBAL_HISTS[np.arange(T), q_idx_tbl[i]].sum() for i in range(q_idx_tbl.shape[0])],
    dtype=np.float32
)  # [M]

# 0-1 归一化得到 FL-RHH 分数
lo, hi = float(raw.min()), float(raw.max())
fl_scores = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)

# ===== 与 CL-RHH 对齐评估 =====
cl_df = pd.read_csv(CL_SCORE_CSV)
if "rhh_score" not in cl_df.columns:
    raise KeyError(f"{CL_SCORE_CSV} 中未找到列 'rhh_score'。")

cl_scores = cl_df["rhh_score"].to_numpy().astype(np.float32)
L_align = min(len(fl_scores), len(cl_scores))
sp = spearmanr(fl_scores[:L_align], cl_scores[:L_align]).correlation
pr = pearsonr(fl_scores[:L_align], cl_scores[:L_align])[0]
mae = mean_absolute_error(cl_scores[:L_align], fl_scores[:L_align])
r2  = r2_score(cl_scores[:L_align], fl_scores[:L_align])

# ===== 估算计算量（Compute）=====
# 这里沿用 CL-RHH 的公式：对所有训练和验证样本生成 hash 的内积算子量
# Ops ≈ (N_train_total + N_val) * BITS * 2 * d  （乘 + 加）
compute_ops = float((N_train_total + N_val) * BITS * 2 * d)
compute_gop = compute_ops / 1e9
print(f"[FL-RHH] 估算计算量 compute_ops = {compute_ops:.3e}, "
      f"即 compute_gop ≈ {compute_gop:.4f} GOp")

# ===== 全流程时间 =====
time_sec = time.time() - t_global_start
print(f"[FL-RHH] 全流程总时间 time_sec = {time_sec:.3f} s")

# ===== 落盘：CSV + 文本 + NPZ（含开销信息）=====
score_csv_path = OUT_DIR / f"fl_rhh_scores_b{BITS}_T{T}_B{B}.csv"
align_txt_path = OUT_DIR / f"fl_rhh_vs_cl_align_b{BITS}_T{T}_B{B}.txt"

pd.DataFrame({
    "fl_rhh_score": fl_scores,
    "fl_rhh_raw": raw,
    "T": T,
    "B": B,
    "BITS": BITS
}).to_csv(score_csv_path, index=False)

with open(align_txt_path, "w", encoding="utf-8") as f:
    f.write(
        f"[FL vs CL (bucket T{T}xB{B})] "
        f"Spearman={sp:.4f}, Pearson={pr:.4f}, MAE={mae:.6f}, R2={r2:.4f}\n"
    )

# 统一保存到 npz，方便后续和 CL-RHH 一起读取
np.savez(
    OUT_NPZ,
    fl_rhh_score=fl_scores,
    fl_rhh_raw=raw,
    BITS=BITS,
    T=T,
    B=B,
    n_clients=n_clients,
    n_train_total=N_train_total,
    n_val=N_val,
    n_features=d,
    spearman=sp,
    pearson=pr,
    mae=mae,
    r2=r2,
    time_sec=time_sec,
    compute_ops=compute_ops,
    compute_gop=compute_gop,
    comm_bytes_total=comm_bytes_total,
    comm_kb_total=comm_kb_total,
    comm_kb_per_client=comm_kb_per_client,
)

print(f"[Saved] FL-RHH 分数 -> {score_csv_path}")
print(f"[Saved] FL vs CL 对齐 -> {align_txt_path}")
print(f"[Saved] FL-RHH npz (含时间/计算/通信信息) -> {OUT_NPZ}")
