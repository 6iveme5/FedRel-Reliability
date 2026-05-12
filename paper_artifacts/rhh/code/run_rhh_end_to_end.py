# -*- coding: utf-8 -*-
"""
run_rhh_end_to_end.py  （RHH 增强版：KNN / 自适应半径 / 核加权）
流程：
1) 自动安装 fastapi/uvicorn/requests（清华镜像）
2) 启动 8 个内置客户端（127.0.0.1:8001~8008），每个加载本地训练哈希
3) 服务器生成测试集哈希并二进制下发
4) 客户端返回 5 列分数：s_nn, s_knn, s_count, s_count_adapt, s_kernel
5) 服务器加权聚合并保存到 RHH_Hashes/RHH_GLOBAL_TEST_SCORES_b{BITS}.npz
"""

import os, sys, time, math, socket, subprocess, threading
from typing import List, Tuple
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR    = os.path.dirname(CURRENT_DIR)
FLDATA_DIR  = os.path.join(ROOT_DIR, 'Data', 'FLData')
CLDATA_DIR  = os.path.join(ROOT_DIR, 'Data', 'CLData')
VAL_PATH    = os.path.join(CLDATA_DIR, 'valData_cleaned.csv')
RHH_DIR     = os.path.join(CURRENT_DIR, "RHH_Hashes")
os.makedirs(RHH_DIR, exist_ok=True)

# ===== 参数 =====
BITS        = 256
SEED        = 42
RADIUS_R    = 8          # 固定半径计数
K_NEIGHBORS = 10         # KNN 平均
SAMPLE_FOR_ADAPT = 1000  # 估计自适应半径与 alpha 时的样本数上限
ADAPT_Q     = 0.15       # 自近邻距离分位数（15%）作为自适应半径
BITORDER    = "little"
HOST        = "127.0.0.1"
BASE_PORT   = 8001
CHUNK_SIZE  = 512        # 每批下发的测试样本数
# =================

def ensure_packages():
    need = []
    try: import fastapi  # noqa
    except Exception: need.append("fastapi")
    try: import uvicorn  # noqa
    except Exception: need.append("uvicorn")
    try: import requests  # noqa
    except Exception: need.append("requests")
    if not need: return
    print("[SETUP] 安装依赖：", need)
    rc = subprocess.call([sys.executable, "-m", "pip", "install", "-i",
                          "https://pypi.tuna.tsinghua.edu.cn/simple"] + need)
    if rc != 0:
        print("[SETUP] 依赖安装失败。")
        sys.exit(1)
ensure_packages()

import numpy as np, pandas as pd, requests
from fastapi import FastAPI, Request, Response
from sklearn.preprocessing import StandardScaler
import uvicorn

# ===== 工具 =====
def _read_csv_select_cols(path, feature_cols, target_col):
    df = pd.read_csv(path)
    for c in feature_cols + [target_col]:
        if c not in df.columns: df[c] = np.nan
    X_df = df[feature_cols].copy()
    for c in feature_cols:
        X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
    med = X_df.median(numeric_only=True)
    X_df = X_df.fillna(med)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)
    return X_df, y

def _l2_normalize_rows(X, eps=1e-12):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return X / n

def bytes_to_human(n: int) -> str:
    x = float(n)
    for u in ["B","KB","MB","GB","TB"]:
        if x < 1024: return f"{x:.2f} {u}"
        x /= 1024
    return f"{x:.2f} PB"

def build_popcount_table():
    arr = np.arange(256, dtype=np.uint8)
    return np.unpackbits(arr[:, None], axis=1).sum(axis=1).astype(np.uint8)
POPCOUNT_TBL = build_popcount_table()

# ===== 特征与关键文件 =====
feature_cols = [
    'patientGender', 'patientAge', 'glasgowScale', 'hematocrit', 'hemoglobin',
    'leucocitos', 'lymphocytes', 'urea', 'creatinine', 'platelets', 'diuresis',
    'SBP', 'DBP', 'glasgowScale_missing'
]
target_col = 'outcomeType'
d = len(feature_cols)
W_PATH      = os.path.join(RHH_DIR, f"RHH_W_b{BITS}_seed{SEED}.npy")
SCALER_PATH = os.path.join(RHH_DIR, "global_scaler_stats.npz")

def fit_and_save_global_scaler() -> StandardScaler:
    train_files = [
        "2ª_MOSSORÓ.csv", "5ª_SANTA_CRUZ.csv", "7ª_METROPOLITANA.csv", "4ª_CAICÓ.csv",
        "3ª_JOÃO_CAMARA.csv", "8ª_AÇU.csv", "1ª_SÃO_JOSÉ_DE_MIPIBU.csv", "6ª_PAU_DOS_FERROS.csv"
    ]
    X_all = []
    for fname in train_files:
        fp = os.path.join(FLDATA_DIR, fname)
        if not os.path.exists(fp): continue
        X_df, _ = _read_csv_select_cols(fp, feature_cols, target_col)
        X_all.append(X_df.values.astype(np.float32))
    if not X_all:
        raise RuntimeError("没有客户端 CSV 可用于拟合 StandardScaler。")
    X_all = np.concatenate(X_all, axis=0)
    sc = StandardScaler().fit(X_all)
    np.savez_compressed(SCALER_PATH,
        mean=sc.mean_.astype(np.float32),
        scale=sc.scale_.astype(np.float32),
        var=sc.var_.astype(np.float32),
        n_features=int(X_all.shape[1]),
        feature_cols=np.array(feature_cols, dtype=object))
    print(f"[SCALER] 已保存 -> {SCALER_PATH}")
    return sc

def load_global_scaler() -> StandardScaler:
    if not os.path.exists(SCALER_PATH): return fit_and_save_global_scaler()
    dct = np.load(SCALER_PATH, allow_pickle=True)
    sc = StandardScaler()
    sc.mean_ = dct["mean"]; sc.scale_ = dct["scale"]; sc.var_ = dct["var"]
    sc.n_features_in_ = int(dct["n_features"])
    if sc.n_features_in_ != d: raise ValueError("Scaler 维度不一致")
    return sc

def regen_W_if_missing() -> np.ndarray:
    if os.path.exists(W_PATH):
        W = np.load(W_PATH)
        if W.shape != (BITS, d): raise ValueError("W 形状不一致")
        print(f"[W] 已加载 -> {W_PATH}  形状={W.shape}")
        return W
    rng = np.random.default_rng(SEED)
    W = rng.standard_normal(size=(BITS, d), dtype=np.float64).astype(np.float32)
    np.save(W_PATH, W)
    print(f"[W] 已生成 -> {W_PATH}  形状={W.shape}")
    return W

def discover_clients_from_hashes(bits: int) -> List[Tuple[str, str]]:
    out, prefix, suffix = [], "RHH_", f"_b{bits}.npz"
    for fn in os.listdir(RHH_DIR):
        if fn.startswith(prefix) and fn.endswith(suffix) and "TEST" not in fn and "SCORES" not in fn:
            out.append((fn[len(prefix):-len(suffix)], os.path.join(RHH_DIR, fn)))
    if not out: raise RuntimeError("未发现训练哈希文件。")
    out.sort()
    return out

# ===== 客户端 App（返回 5 列分数） =====
def estimate_adaptive_params(train_packed: np.ndarray, bits: int,
                             sample_max: int = SAMPLE_FOR_ADAPT,
                             q: float = ADAPT_Q, seed: int = 1234):
    n = train_packed.shape[0]
    m = min(sample_max, n)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=m, replace=False)
    dmins = np.empty(m, dtype=np.int32)
    for j, i in enumerate(idx):
        xor = np.bitwise_xor(train_packed, train_packed[i])
        dist = POPCOUNT_TBL[xor].sum(axis=1, dtype=np.int32)
        dist[i] = bits + 1
        dmins[j] = dist.min()
    r_adapt = int(np.quantile(dmins, q))
    p50 = max(int(np.quantile(dmins, 0.5)), 1)
    alpha = float(np.log(2.0) / p50)  # 距离=中位数时权重约 0.5
    return r_adapt, alpha

def make_client_app(client_name: str, train_packed: np.ndarray, bits: int, nbytes: int) -> FastAPI:
    N_TRAIN = int(train_packed.shape[0])
    POP = POPCOUNT_TBL
    R_ADAPT, ALPHA = estimate_adaptive_params(train_packed, bits)

    def hamming_one_to_many(test_row_bytes: np.ndarray) -> np.ndarray:
        xor = np.bitwise_xor(train_packed, test_row_bytes[None, :])
        return POP[xor].sum(axis=1, dtype=np.int32)

    app = FastAPI(title=f"RHH Client - {client_name}")

    @app.get("/ping")
    def ping():
        return {"client": client_name, "n_train": N_TRAIN, "nbytes": nbytes, "bits": bits,
                "r_adapt": int(R_ADAPT), "alpha": float(ALPHA)}

    @app.post("/compute_scores")
    async def compute_scores(request: Request):
        bits_h   = int(request.headers.get("X-Bits"))
        nbytes_h = int(request.headers.get("X-NBytes"))
        m        = int(request.headers.get("X-M"))
        r_fixed  = int(request.headers.get("X-Radius"))
        assert bits_h == bits and nbytes_h == nbytes

        buf = await request.body()
        if len(buf) != m * nbytes: return Response(status_code=400, content=b"bad length")
        test_packed = np.frombuffer(buf, dtype=np.uint8).reshape(m, nbytes)

        # 输出
        s_nn    = np.empty(m, dtype=np.float32)
        s_knn   = np.empty(m, dtype=np.float32)
        s_cnt   = np.empty(m, dtype=np.float32)
        s_cnt_a = np.empty(m, dtype=np.float32)
        s_ker   = np.empty(m, dtype=np.float32)

        K = min(K_NEIGHBORS, N_TRAIN)

        for i in range(m):
            dist = hamming_one_to_many(test_packed[i])               # [N_TRAIN]
            dmin = int(dist.min())
            s_nn[i] = 1.0 - dmin / float(bits)

            # KNN 平均
            part = np.partition(dist, K-1)[:K]
            s_knn[i] = 1.0 - float(part.mean()) / float(bits)

            # 固定半径计数
            s_cnt[i] = float((dist <= r_fixed).sum()) / float(N_TRAIN)

            # 自适应半径计数
            s_cnt_a[i] = float((dist <= R_ADAPT).sum()) / float(N_TRAIN)

            # 核加权平均（对全部训练样本）
            w = np.exp(-ALPHA * dist.astype(np.float32))
            s_ker[i] = float(w.mean())

        cols = 5
        out_bytes = (s_nn.tobytes() + s_knn.tobytes() + s_cnt.tobytes()
                     + s_cnt_a.tobytes() + s_ker.tobytes())
        return Response(content=out_bytes, media_type="application/octet-stream",
                        headers={"X-N-Train": str(N_TRAIN), "X-Cols": str(cols),
                                 "X-R-Adapt": str(int(R_ADAPT)), "X-Alpha": str(float(ALPHA))})
    return app

# ===== Uvicorn 多实例 =====
class UvicornRunner:
    def __init__(self, app: FastAPI, host: str, port: int):
        self.config = uvicorn.Config(app=app, host=host, port=port, log_level="warning")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
    def start(self): self.thread.start()
    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)

def wait_port(host: str, port: int, timeout: float = 10.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            try: s.connect((host, port)); return True
            except Exception: time.sleep(0.2)
    return False

# ===== 主流程 =====
def main():
    # 0) scaler 与 W
    sc = load_global_scaler()
    W  = regen_W_if_missing()

    # 1) 发现客户端并启动
    clients = discover_clients_from_hashes(BITS)
    print(f"[INFO] 发现 {len(clients)} 个客户端：", [c[0] for c in clients])
    runners, endpoints = [], []
    nbytes = (BITS + 7) // 8
    for idx, (cname, npz_path) in enumerate(clients):
        data = np.load(npz_path)
        train_packed = data["hash_packed"]
        if train_packed.shape[1] != nbytes: raise ValueError(f"{cname} nbytes 不匹配")
        port = BASE_PORT + idx
        app = make_client_app(cname, train_packed, BITS, nbytes)
        runner = UvicornRunner(app, HOST, port); runner.start()
        if not wait_port(HOST, port, timeout=10.0): raise RuntimeError(f"{cname} 端口 {port} 启动失败")
        r = requests.get(f"http://{HOST}:{port}/ping", timeout=3); r.raise_for_status()
        print(f"[CLIENT] {cname} on http://{HOST}:{port}")
        runners.append(runner); endpoints.append(f"http://{HOST}:{port}/compute_scores")

    try:
        # 2) 服务器生成测试集哈希
        Xv_df, yv = _read_csv_select_cols(VAL_PATH, feature_cols, target_col)
        Xv = sc.transform(Xv_df.values.astype(np.float32))
        Xv = _l2_normalize_rows(Xv)
        logits = Xv @ W.T.astype(np.float32, copy=False)
        Bv_bool = (logits >= 0)
        Bv_packed = np.packbits(Bv_bool, axis=1, bitorder=BITORDER)
        m = Bv_packed.shape[0]
        nbytes = Bv_packed.shape[1]
        test_hash_path = os.path.join(RHH_DIR, f"RHH_TEST_b{BITS}.npz")
        np.savez_compressed(test_hash_path, hash_packed=Bv_packed, n_bits=BITS, n_samples=m,
                            nbytes=nbytes, split="test")
        print(f"[Server] 测试集哈希已保存 -> {test_hash_path}  形状={Bv_bool.shape}")

        # 3) 下发并收集
        total_down = 0; total_up = 0
        per_client_ntrain = []
        # 每列的 per-client 列表
        cols = 5
        snn_list, sknn_list, scnt_list, scntA_list, sker_list = [], [], [], [], []
        num_chunks = math.ceil(m / CHUNK_SIZE)

        for ep_i, url in enumerate(endpoints):
            snn_all, sknn_all, scnt_all, scntA_all, sker_all = [], [], [], [], []
            n_train_client = None
            for k in range(num_chunks):
                lo, hi = k * CHUNK_SIZE, min((k + 1) * CHUNK_SIZE, m)
                chunk = Bv_packed[lo:hi]; mb = int(chunk.shape[0])
                chunk_bytes = chunk.tobytes()
                headers = {"Content-Type": "application/octet-stream",
                           "X-Bits":   str(BITS),
                           "X-NBytes": str(nbytes),
                           "X-M":      str(mb),
                           "X-Radius": str(RADIUS_R)}
                resp = requests.post(url, data=chunk_bytes, headers=headers, timeout=120)
                resp.raise_for_status()
                total_down += len(chunk_bytes); total_up += len(resp.content)
                ret_cols = int(resp.headers.get("X-Cols", "5"))
                assert ret_cols == cols
                buf = resp.content; expect = mb * 4 * cols
                if len(buf) != expect: raise RuntimeError(f"响应体大小异常 {len(buf)} vs {expect}")
                # 顺序：s_nn, s_knn, s_count, s_count_adapt, s_kernel
                offset = 0
                s_nn    = np.frombuffer(buf[offset:offset+mb*4], dtype=np.float32).copy(); offset += mb*4
                s_knn   = np.frombuffer(buf[offset:offset+mb*4], dtype=np.float32).copy(); offset += mb*4
                s_cnt   = np.frombuffer(buf[offset:offset+mb*4], dtype=np.float32).copy(); offset += mb*4
                s_cnt_a = np.frombuffer(buf[offset:offset+mb*4], dtype=np.float32).copy(); offset += mb*4
                s_ker   = np.frombuffer(buf[offset:offset+mb*4], dtype=np.float32).copy(); offset += mb*4

                n_train_client = int(resp.headers.get("X-N-Train", "0"))
                snn_all.append(s_nn); sknn_all.append(s_knn)
                scnt_all.append(s_cnt); scntA_all.append(s_cnt_a); sker_all.append(s_ker)

            per_client_ntrain.append(n_train_client)
            snn_list.append(np.concatenate(snn_all, axis=0))
            sknn_list.append(np.concatenate(sknn_all, axis=0))
            scnt_list.append(np.concatenate(scnt_all, axis=0))
            scntA_list.append(np.concatenate(scntA_all, axis=0))
            sker_list.append(np.concatenate(sker_all, axis=0))
            print(f"[Server] 收到客户端 {ep_i+1}/{len(endpoints)} 分数，n_train={n_train_client}")

        # 4) 加权聚合（按 n_train）
        per_client_ntrain = np.array(per_client_ntrain, dtype=np.float64)
        w = per_client_ntrain / per_client_ntrain.sum()
        def wavg(stacked):  # stacked: [K, m]
            return (w[:, None] * stacked).sum(axis=0).astype(np.float32)

        s_nn_global       = wavg(np.stack(snn_list,  axis=0))
        s_knn_global      = wavg(np.stack(sknn_list,  axis=0))
        s_count_global    = wavg(np.stack(scnt_list,  axis=0))
        s_count_adapt_global = wavg(np.stack(scntA_list, axis=0))
        s_kernel_global   = wavg(np.stack(sker_list,  axis=0))

        out_path = os.path.join(RHH_DIR, f"RHH_GLOBAL_TEST_SCORES_b{BITS}.npz")
        np.savez_compressed(out_path,
            s_nn_global=s_nn_global,
            s_knn_global=s_knn_global,
            s_count_global=s_count_global,
            s_count_adapt_global=s_count_adapt_global,
            s_kernel_global=s_kernel_global,
            weights=w.astype(np.float32),
            bits=np.array(BITS, dtype=np.int32),
            radius_r=np.array(RADIUS_R, dtype=np.int32),
            m=np.array(m, dtype=np.int32),
            nbytes=np.array(nbytes, dtype=np.int32))
        print(f"[Server] 全局分数已保存 -> {out_path}")

        print("\n====== 实际通信字节（仅负载）======")
        print(f"下行（测试哈希）: {bytes_to_human(total_down)}")
        print(f"上行（分数回传）: {bytes_to_human(total_up)}")
        print(f"总计: {bytes_to_human(total_down + total_up)}")

        FLOPS_HASH_TEST_SERVER = 2 * m * d * BITS
        total_train = int(per_client_ntrain.sum())
        BITOPS_QUERY_CLIENTS = m * total_train * BITS
        print("\n====== 计算量（估算）======")
        print(f"服务器测试哈希 FLOPs: {FLOPS_HASH_TEST_SERVER:.2e}")
        print(f"客户端海明距离位运算: {BITOPS_QUERY_CLIENTS:.2e} bit-ops")

    finally:
        print("\n[SHUTDOWN] 关闭客户端服务...")
        for r in runners:
            try: r.stop()
            except Exception: pass
        print("[SHUTDOWN] 完成。")

if __name__ == "__main__":
    main()
