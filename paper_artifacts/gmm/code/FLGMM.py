# -*- coding: utf-8 -*-
"""
Federated GMM (with complexity & communication estimation)
- 读取各客户端 CSV（特征见 feature_cols）
- 拟合全局 StandardScaler（当前实现：集中收集拼接后拟合）
- 各客户端：标准化 + 拟合本地 GMM
- 分量对齐（匈牙利匹配），参数聚合为全局 GMM
- 评估验证集 log-density，并输出 0-1 可靠性（基于全局训练 log-density 拟合 MinMax）
- 估算计算开销与通信开销，输出 JSON 与 CSV
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
from scipy.optimize import linear_sum_assignment
import joblib
from datetime import datetime

# ====== 基本配置 ======
SEED = 42
N_COMPONENTS = 2
COV_TYPE = 'full'            # 可选：'full' 或 'diag'
REG_COVAR = 1e-6
MAX_ITER = 200
DTYPE_TRANSMIT = 'float64'   # 'float64' 或 'float32'

# ====== 路径 ======
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(os.path.dirname(CURRENT_DIR), 'Data')
FLDATA_DIR  = os.path.join(DATA_DIR, 'FLData')
CLDATA_DIR  = os.path.join(DATA_DIR, 'CLData')
SHARED_DIR  = os.path.join(CURRENT_DIR, "shared")
os.makedirs(SHARED_DIR, exist_ok=True)

# ====== 特征列与客户端文件 ======
feature_cols = [
    'patientGender', 'patientAge', 'glasgowScale', 'hematocrit', 'hemoglobin',
    'leucocitos', 'lymphocytes', 'urea', 'creatinine', 'platelets', 'diuresis',
    'SBP', 'DBP', 'glasgowScale_missing'
]

client_csvs = [
    "2ª_MOSSORÓ.csv", "5ª_SANTA_CRUZ.csv", "7ª_METROPOLITANA.csv", "4ª_CAICÓ.csv",
    "3ª_JOÃO_CAMARA.csv", "8ª_AÇU.csv", "1ª_SÃO_JOSÉ_DE_MIPIBU.csv", "6ª_PAU_DOS_FERROS.csv"
]

# ====== 复杂度工具 ======
def _per_iter_cost_local(n, d, k, covariance_type):
    """每轮 EM 的主导运算量（数量级）"""
    if covariance_type == 'full':
        # E/M 步：~ 2 n k d^2 ; 协方差分解：~ k d^3
        return 2 * n * k * (d ** 2) + k * (d ** 3)
    elif covariance_type == 'diag':
        # E/M 步：~ 2 n k d ; 无 d^3
        return 2 * n * k * d
    else:
        raise ValueError("只支持 full/diag")

def _score_ops(n, d, k, covariance_type):
    """score_samples 一次的数量级"""
    if covariance_type == 'full':
        return n * k * (d ** 2)
    elif covariance_type == 'diag':
        return n * k * d
    else:
        raise ValueError("只支持 full/diag")

def _align_ops(k, d):
    """匈牙利匹配 + 简单代价计算数量级（很小）"""
    # 代价矩阵构造：O(k^2 d)；匈牙利：O(k^3)
    return k * k * d + k ** 3

def _aggregate_ops(C, k, d, covariance_type):
    """服务器参数聚合数量级（很小）"""
    if covariance_type == 'full':
        return C * k * (d ** 2)
    elif covariance_type == 'diag':
        return C * k * d
    else:
        raise ValueError("只支持 full/diag")

def _human_ops(n_ops: int):
    if n_ops >= 10**9:
        return f"{n_ops/1e9:.3f} GOp"
    elif n_ops >= 10**6:
        return f"{n_ops/1e6:.3f} MOp"
    elif n_ops >= 10**3:
        return f"{n_ops/1e3:.3f} KOp"
    return str(n_ops)

# ====== 通信工具 ======
def estimate_gmm_param_count(n_components, n_features, cov_type='full'):
    if cov_type == 'full':
        cov_elems = n_features * n_features
    elif cov_type == 'diag':
        cov_elems = n_features
    else:
        raise ValueError("只支持 full/diag")
    weights = n_components
    means   = n_components * n_features
    covs    = n_components * cov_elems
    return weights + means + covs  # 参数个数

def float_bytes(dtype_name):
    return 8 if dtype_name.lower() == 'float64' else 4

# ====== 1) 读取数据，拟合全局 scaler（当前实现为集中式拟合）======
all_train_X = []
client_X = []
client_ns = []
missing = []

for csv_file in client_csvs:
    fpath = os.path.join(FLDATA_DIR, csv_file)
    if not os.path.exists(fpath):
        print(f"[WARN] 缺少文件：{fpath}")
        missing.append(csv_file)
        continue
    df = pd.read_csv(fpath)
    X = df[feature_cols].astype(float).dropna().values
    if X.shape[0] == 0:
        print(f"[WARN] {csv_file} 无有效样本，跳过")
        continue
    all_train_X.append(X)
    client_X.append(X)
    client_ns.append(X.shape[0])

if len(all_train_X) == 0:
    raise RuntimeError("未读取到任何客户端训练数据。")

all_train_X_concat = np.concatenate(all_train_X, axis=0)
d = all_train_X_concat.shape[1]
C = len(client_X)

scaler = StandardScaler().fit(all_train_X_concat)
joblib.dump(scaler, os.path.join(FLDATA_DIR, "scaler.pkl"))
print("[INFO] 全局 scaler 已保存:", os.path.join(FLDATA_DIR, "scaler.pkl"))

# ====== 2) 各客户端拟合本地 GMM ======
gmms = []
iters_each = []
for X in client_X:
    Xs = scaler.transform(X)
    gmm = GaussianMixture(
        n_components=N_COMPONENTS,
        covariance_type=COV_TYPE,
        reg_covar=REG_COVAR,
        random_state=SEED,
        init_params='kmeans',
        max_iter=MAX_ITER
    )
    gmm.fit(Xs)
    gmms.append(gmm)
    iters_each.append(int(getattr(gmm, "n_iter_", 0) or 0))
print(f"[INFO] 聚合 {len(gmms)} 个客户端 GMM")

# ====== 3) 分量对齐（匈牙利匹配）======
ref_means = gmms[0].means_

def align_to_ref(gmm, ref_means):
    cost = np.linalg.norm(gmm.means_[:, None, :] - ref_means[None, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    gmm.weights_     = gmm.weights_[row_ind]
    gmm.means_       = gmm.means_[row_ind]
    gmm.covariances_ = gmm.covariances_[row_ind]
    return gmm

gmms_aligned = [gmms[0]]
for g in gmms[1:]:
    gmms_aligned.append(align_to_ref(g, ref_means))

# ====== 4) 参数聚合（带均值差项）======
n_features = d
K = N_COMPONENTS
client_ns = np.array(client_ns, dtype=np.float64)
n_sum = int(client_ns.sum())

agg_weights = np.zeros(K, dtype=np.float64)
agg_means   = np.zeros((K, n_features), dtype=np.float64)
agg_covs    = np.zeros((K, n_features, n_features), dtype=np.float64)

for j in range(K):
    N_j = 0.0
    for g, n in zip(gmms_aligned, client_ns):
        N_j += n * g.weights_[j]
    if N_j <= 0:
        continue
    num_mu = np.zeros(n_features, dtype=np.float64)
    for g, n in zip(gmms_aligned, client_ns):
        num_mu += n * g.weights_[j] * g.means_[j]
    mu_j = num_mu / N_j

    Sigma = np.zeros((n_features, n_features), dtype=np.float64)
    for g, n in zip(gmms_aligned, client_ns):
        mu_ij = g.means_[j]
        cov_ij = g.covariances_[j]
        diff = (mu_ij - mu_j).reshape(-1, 1)
        Sigma += n * g.weights_[j] * (cov_ij + diff @ diff.T)
    Sigma /= N_j

    agg_weights[j] = N_j
    agg_means[j]   = mu_j
    agg_covs[j]    = Sigma

agg_weights = agg_weights / agg_weights.sum()

agg_gmm = GaussianMixture(n_components=K, covariance_type=COV_TYPE, reg_covar=REG_COVAR)
agg_gmm.weights_ = agg_weights
agg_gmm.means_   = agg_means
agg_gmm.covariances_ = agg_covs
agg_gmm.precisions_cholesky_ = _compute_precision_cholesky(agg_covs, COV_TYPE)
agg_gmm.converged_ = True
agg_gmm.n_iter_ = 0

fed_model_path = os.path.join(FLDATA_DIR, 'fed_gmm_model.pkl')
joblib.dump(agg_gmm, fed_model_path)
print("[INFO] 全局 GMM 模型已保存:", fed_model_path)

# ====== 5) 验证集与 0-1 可靠性导出 ======
val_path_cl = os.path.join(CLDATA_DIR, 'valData_cleaned.csv')
val_path_fl = os.path.join(FLDATA_DIR, 'valData_cleaned.csv')
VAL_PATH = val_path_cl if os.path.exists(val_path_cl) else val_path_fl

df_val = pd.read_csv(VAL_PATH)
X_val = df_val[feature_cols].astype(float).dropna().values
X_val_scaled = scaler.transform(X_val)

log_dens = agg_gmm.score_samples(X_val_scaled)  # log p(x)
dens = np.exp(log_dens)

# 训练 log-density（用于 MinMax）
train_logdens_all = []
for X in client_X:
    Xs = scaler.transform(X)
    ld = agg_gmm.score_samples(Xs)
    train_logdens_all.append(ld)
train_logdens_all = np.concatenate(train_logdens_all, axis=0).reshape(-1, 1)

mm = MinMaxScaler().fit(train_logdens_all)
train_rel = mm.transform(train_logdens_all).ravel()

pd.DataFrame({"reliability": train_rel}).to_csv(
    os.path.join(SHARED_DIR, "reliability_gmm_train.csv"), index=False
)
val_rel = mm.transform(log_dens.reshape(-1, 1)).ravel()
pd.DataFrame({"reliability": val_rel}).to_csv(
    os.path.join(SHARED_DIR, "reliability_gmm_val.csv"), index=False
)
print("[SAVED]", os.path.join(SHARED_DIR, "reliability_gmm_train.csv"))
print("[SAVED]", os.path.join(SHARED_DIR, "reliability_gmm_val.csv"))

# ====== 6) 复杂度与通信估算 ======
# 6.1 预处理（fit + transform）
#   - 拟合 scaler：~ n_sum * d
#   - 各端 transform：~ sum_i n_i * d
preprocess_ops = n_sum * d + n_sum * d  # fit + transform 合计 ~ 2 n_sum d

# 6.2 本地训练（按各端真实 n_iter_ 统计）
training_ops = 0
training_detail_rows = []
for idx, (n_i, I_i) in enumerate(zip(client_ns.tolist(), iters_each), start=1):
    per_iter = _per_iter_cost_local(int(n_i), d, K, COV_TYPE)
    ops_i = I_i * per_iter
    training_ops += ops_i
    training_detail_rows.append({
        "client": idx,
        "n_samples": int(n_i),
        "iters": int(I_i),
        "approx_ops": int(ops_i)
    })

# 6.3 对齐与聚合（很小）
align_ops_total = 0
for _ in range(C-1):
    align_ops_total += _align_ops(K, d)
aggregate_ops_total = _aggregate_ops(C, K, d, COV_TYPE)

# 6.4 打分：训练与验证
score_train_ops = _score_ops(n_sum, d, K, COV_TYPE)
score_val_ops   = _score_ops(X_val.shape[0], d, K, COV_TYPE)
scoring_ops = score_train_ops + score_val_ops

# 6.5 总开销
total_ops = int(preprocess_ops + training_ops + align_ops_total + aggregate_ops_total + scoring_ops)

# 6.6 通信（上传本地 GMM 参数；下发全局 GMM 与 StandardScaler）
param_count = estimate_gmm_param_count(K, d, COV_TYPE)
b_each = float_bytes(DTYPE_TRANSMIT)

upload_per_client_bytes = param_count * b_each
upload_total_bytes = upload_per_client_bytes * C

download_gmm_per_client_bytes = param_count * b_each
download_scaler_per_client_bytes = (2 * d) * b_each  # mean + scale
download_total_bytes = C * (download_gmm_per_client_bytes + download_scaler_per_client_bytes)

# ====== 7) 导出 JSON 与 CSV ======
summary = {
    "timestamp": datetime.now().isoformat(timespec='seconds'),
    "settings": {
        "n_clients": C,
        "n_sum": n_sum,
        "n_val": int(X_val.shape[0]),
        "d": d,
        "k": K,
        "covariance_type": COV_TYPE,
        "reg_covar": REG_COVAR,
        "max_iter": MAX_ITER,
        "dtype_transmit": DTYPE_TRANSMIT
    },
    "paths": {
        "fed_model": str(fed_model_path),
        "reliability_train_csv": os.path.join(SHARED_DIR, "reliability_gmm_train.csv"),
        "reliability_val_csv": os.path.join(SHARED_DIR, "reliability_gmm_val.csv")
    },
    "complexity": {
        "preprocess_ops": int(preprocess_ops),
        "training_ops": int(training_ops),
        "alignment_ops": int(align_ops_total),
        "aggregation_ops": int(aggregate_ops_total),
        "scoring_ops": int(scoring_ops),
        "total_ops": int(total_ops),
        "human_readable": {
            "preprocess": _human_ops(int(preprocess_ops)),
            "training": _human_ops(int(training_ops)),
            "alignment": _human_ops(int(align_ops_total)),
            "aggregation": _human_ops(int(aggregate_ops_total)),
            "scoring": _human_ops(int(scoring_ops)),
            "total": _human_ops(int(total_ops))
        },
        "per_client_training_detail": training_detail_rows
    },
    "communication": {
        "param_count_per_model": int(param_count),
        "upload_bytes_per_client": int(upload_per_client_bytes),
        "upload_bytes_total": int(upload_total_bytes),
        "download_bytes_per_client": int(download_gmm_per_client_bytes + download_scaler_per_client_bytes),
        "download_bytes_total": int(download_total_bytes),
        "human_readable": {
            "upload_per_client": f"{upload_per_client_bytes/1024:.2f} KB",
            "upload_total": f"{upload_total_bytes/1024:.2f} KB",
            "download_per_client": f"{(download_gmm_per_client_bytes+download_scaler_per_client_bytes)/1024:.2f} KB",
            "download_total": f"{download_total_bytes/1024:.2f} KB"
        }
    }
}

# 写 JSON
json_path = os.path.join(SHARED_DIR, "run_summary_fl_gmm.json")
Path(json_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("[SAVED]", json_path)

# 写 CSV（细节）
rows = []
for r in training_detail_rows:
    rows.append({
        "phase": "train_client",
        "client": r["client"],
        "n_samples": r["n_samples"],
        "iters": r["iters"],
        "approx_ops": r["approx_ops"]
    })
rows.append({"phase": "preprocess", "client": "", "n_samples": n_sum, "iters": "", "approx_ops": int(preprocess_ops)})
rows.append({"phase": "align", "client": "", "n_samples": "", "iters": "", "approx_ops": int(align_ops_total)})
rows.append({"phase": "aggregate", "client": "", "n_samples": "", "iters": "", "approx_ops": int(aggregate_ops_total)})
rows.append({"phase": "score_train", "client": "", "n_samples": n_sum, "iters": "", "approx_ops": int(score_train_ops)})
rows.append({"phase": "score_val", "client": "", "n_samples": int(X_val.shape[0]), "iters": "", "approx_ops": int(score_val_ops)})
rows.append({"phase": "total", "client": "", "n_samples": "", "iters": "", "approx_ops": int(total_ops)})

comm_rows = [
    {"name": "param_count_per_model", "value": int(param_count)},
    {"name": "upload_bytes_per_client", "value": int(upload_per_client_bytes)},
    {"name": "upload_bytes_total", "value": int(upload_total_bytes)},
    {"name": "download_bytes_per_client", "value": int(download_gmm_per_client_bytes + download_scaler_per_client_bytes)},
    {"name": "download_bytes_total", "value": int(download_total_bytes)},
]

csv_path = os.path.join(SHARED_DIR, "complexity_breakdown_fl_gmm.csv")
df_out = pd.DataFrame(rows + [{"phase": "---- comm ----", "client": "", "n_samples": "", "iters": "", "approx_ops": ""}] +
                      [{"phase": "comm", "client": c["name"], "n_samples": "", "iters": "", "approx_ops": c["value"]} for c in comm_rows])
df_out.to_csv(csv_path, index=False)
print("[SAVED]", csv_path)

# 控制台友好打印
print("\n[COMPLEXITY] human-readable")
for k,v in summary["complexity"]["human_readable"].items():
    print(f"  {k:12s}: {v}")
print("\n[COMM] human-readable")
for k,v in summary["communication"]["human_readable"].items():
    print(f"  {k:18s}: {v}")
