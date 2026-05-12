# fl_rhh_client_service.py
import os
import base64
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# ==== 基本配置 ====
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RHH_DIR = os.path.join(CURRENT_DIR, "RHH_Hashes")

# 修改为该客户端的名称（对应训练哈希文件名中的 {client_name}）
CLIENT_NAME = os.environ.get("CLIENT_NAME", "7ª_METROPOLITANA")
BITS = int(os.environ.get("BITS", "256"))
RADIUS_R = int(os.environ.get("RADIUS_R", "8"))
BITORDER = "little"

# ==== 训练哈希加载 ====
train_npz = os.path.join(RHH_DIR, f"RHH_{CLIENT_NAME}_b{BITS}.npz")
if not os.path.exists(train_npz):
    raise FileNotFoundError(f"缺少训练哈希文件: {train_npz}")

data = np.load(train_npz)
TRAIN_PACKED = data["hash_packed"]     # [n_train, nbytes] uint8
N_TRAIN = int(data["n_samples"])
NBYTES = TRAIN_PACKED.shape[1]

# popcount 查表（0..255）
POPCOUNT_TBL = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint8)

def hamming_one_to_many(test_row_bytes: np.ndarray, train_packed: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(train_packed, test_row_bytes[None, :])  # [n_train, nbytes]
    return POPCOUNT_TBL[xor].sum(axis=1, dtype=np.int32)

# ==== 输入/输出模型 ====
class TestHashPayload(BaseModel):
    bits: int
    nbytes: int
    m: int
    radius_r: int
    data_b64: str  # Base64 of packed bytes, shape = [m, nbytes], dtype=uint8

class ScoreResponse(BaseModel):
    client: str
    n_train: int
    s_nn_b64: str      # float32 [m]
    s_count_b64: str   # float32 [m]

app = FastAPI(title=f"RHH Client Service - {CLIENT_NAME}")

@app.get("/ping")
def ping():
    return {"client": CLIENT_NAME, "status": "ok", "n_train": N_TRAIN, "nbytes": NBYTES}

@app.post("/compute_scores", response_model=ScoreResponse)
def compute_scores(payload: TestHashPayload):
    assert payload.bits == BITS, "bits 不一致"
    assert payload.nbytes == NBYTES, "nbytes 不一致"
    m = payload.m
    r = payload.radius_r

    # 还原测试集打包字节
    test_bytes = base64.b64decode(payload.data_b64)
    test_packed = np.frombuffer(test_bytes, dtype=np.uint8).reshape(m, NBYTES)

    dmins = np.empty(m, dtype=np.int32)
    counts_r = np.empty(m, dtype=np.int32)

    for i in range(m):
        dist = hamming_one_to_many(test_packed[i], TRAIN_PACKED)
        dmins[i] = dist.min()
        counts_r[i] = int((dist <= r).sum())

    # 分数
    s_nn = 1.0 - dmins.astype(np.float32) / float(BITS)     # [m]
    s_count = counts_r.astype(np.float32) / float(N_TRAIN)  # [m]

    # 序列化为 Base64（float32）
    s_nn_b64 = base64.b64encode(s_nn.tobytes()).decode("ascii")
    s_count_b64 = base64.b64encode(s_count.tobytes()).decode("ascii")

    return ScoreResponse(
        client=CLIENT_NAME,
        n_train=N_TRAIN,
        s_nn_b64=s_nn_b64,
        s_count_b64=s_count_b64,
    )

# 运行： uvicorn fl_rhh_client_service:app --host 0.0.0.0 --port 8001
