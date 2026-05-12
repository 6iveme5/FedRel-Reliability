import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr, pearsonr
import torch
import torch.nn as nn

# ====== 需要你检查的路径 ======
DATA_DIR = Path("../Data/CLData")  # 你的集中式数据目录
TRAIN_CSV = DATA_DIR / "trainData_cleaned.csv"
VAL_CSV   = DATA_DIR / "valData_cleaned.csv"

# 复用 FL 的超平面或用同样的种子重新生成
RHH_HASH_DIR = Path("FL_RHH/RHH_Hashes")   # 如需直接读取 .npy，可放到这里
HYPER_JSON   = Path("FL_RHH/hyperplane_gen_config.json")  # 可选：记录表数/位数/种子

# 如果你已有全局模型（与 FL 相同编码器），用于提取 embedding
MODEL_PATH = Path("shared/global_model_round_final.pth")  # 如无则改成你的路径
USE_MODEL  = MODEL_PATH.exists()  # 没有模型也可跳过，直接用原始特征

# 输出
OUT_DIR   = Path("CL_RHH/shared"); OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV   = OUT_DIR / "cl_rhh_reliability.csv"
METRICS_TXT = OUT_DIR / "cl_rhh_eval_metrics.txt"

# ====== RHH 配置（与 FL 保持一致）======
T = 8   # 表数
B = 16  # 每表超平面数
SEED = 2025

# ====== 你是否有 KDE 的对齐分数用于对比 ======
# 如果有，把它的 CSV 路径填上（包含列 'reliability_kde'，索引与 VAL 对齐）
KDE_CSV: Optional[Path] = None  # 例如 Path("groundtruth/kde_val_scores.csv")

# ========== 简单的编码器占位（如果你需要加载现成模型则替换） ==========
class SimpleMLPEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, emb_dim)
        )
    def forward(self, x):
        return self.net(x)

def load_encoder(model_path: Path, in_dim: int, emb_dim: int = 32) -> nn.Module:
    model = SimpleMLPEncoder(in_dim, emb_dim)
    if model_path.exists():
        sd = torch.load(model_path, map_location="cpu")
        # 兼容：如果保存的是整个模型
        if isinstance(sd, dict) and "state_dict" in sd:
            model.load_state_dict(sd["state_dict"], strict=False)
        elif isinstance(sd, dict):
            try:
                model.load_state_dict(sd, strict=False)
            except Exception:
                pass
        else:
            model = sd
    model.eval()
    return model

# ========== 数据与特征 ==========
def load_xy(csv_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], list]:
    df = pd.read_csv(csv_path)
    # 你数据的特征列名（如已标准化，则可直接用全部数值列）
    feat_cols = [c for c in df.columns if c not in ["outcomeType", "label", "y"]]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = None
    for name in ["outcomeType", "label", "y"]:
        if name in df.columns:
            y = df[name].to_numpy()
            break
    return X, y, feat_cols

def extract_embeds(X: np.ndarray, model: Optional[nn.Module]) -> np.ndarray:
    if model is None:
        # 无模型时，直接把原始特征当作“embedding”
        embeds = X.copy()
    else:
        with torch.no_grad():
            t = torch.from_numpy(X)
            z = model(t)
            # L2 归一化（与 FL 一致）
            z = z / (z.norm(dim=1, keepdim=True) + 1e-8)
            embeds = z.cpu().numpy().astype(np.float32)
    return embeds

# ========== 超平面 ==========
def load_or_make_hyperplanes(t: int, b: int, dim: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    hp = np.random.normal(0.0, 1.0, size=(t, b, dim)).astype(np.float32)
    return hp

# ========== 指标 ==========
def eval_against_kde(pred: np.ndarray, kde: np.ndarray) -> dict:
    sp = spearmanr(pred, kde).correlation
    pr = pearsonr(pred, kde)[0]
    mae = mean_absolute_error(kde, pred)
    r2 = r2_score(kde, pred)
    return {"Spearman": float(sp), "Pearson": float(pr), "MAE": float(mae), "R2": float(r2)}

def main():
    from rhh_reliability import rhh_reliability

    # 1) 加载数据
    X_tr, y_tr, feat_cols = load_xy(TRAIN_CSV)
    X_va, y_va, _ = load_xy(VAL_CSV)

    # 2) 加载/构建编码器并提取 embedding（与 FL 一致的层）
    in_dim = X_tr.shape[1]
    model = load_encoder(MODEL_PATH, in_dim, emb_dim=32) if USE_MODEL else None
    Z_tr = extract_embeds(X_tr, model)  # [N, D]
    Z_va = extract_embeds(X_va, model)  # [M, D]

    # 3) 准备超平面（可换成从 FL_RHH/RHH_Hashes 读取）
    hyperplanes = load_or_make_hyperplanes(T, B, Z_tr.shape[1], SEED)

    # 4) 计算 RHH 分数（两种模式二选一，建议先用 bucket_count 更快）
    scores_bc, raw_bc = rhh_reliability(Z_tr, Z_va, hyperplanes, mode="bucket_count")
    scores_ld, raw_ld = rhh_reliability(Z_tr, Z_va, hyperplanes, mode="lsh_density", topk=50)

    # 5) 如有 KDE 分数则评估
    metrics = {}
    if KDE_CSV is not None and KDE_CSV.exists():
        kde_df = pd.read_csv(KDE_CSV)
        # 兼容列名
        for col in ["reliability_kde", "reliability_kde_rank01", "kde"]:
            if col in kde_df.columns:
                kde = kde_df[col].to_numpy()
                break
        else:
            raise ValueError("KDE_CSV 未找到可靠性列")
        # 对齐长度
        L = min(len(scores_bc), len(kde))
        metrics["bucket_count"] = eval_against_kde(scores_bc[:L], kde[:L])
        metrics["lsh_density"]  = eval_against_kde(scores_ld[:L], kde[:L])

    # 6) 落盘
    out = pd.DataFrame({
        "rhh_bucket_count": scores_bc,
        "rhh_bucket_raw":  raw_bc,
        "rhh_lsh_density": scores_ld,
        "rhh_lsh_raw":     raw_ld
    })
    out.to_csv(OUT_CSV, index=False)

    with open(METRICS_TXT, "w", encoding="utf-8") as f:
        if metrics:
            for k, v in metrics.items():
                f.write(f"[{k}] Spearman={v['Spearman']:.4f}, Pearson={v['Pearson']:.4f}, "
                        f"MAE={v['MAE']:.6f}, R2={v['R2']:.4f}\n")
        else:
            f.write("未提供 KDE 对齐分数，已仅导出 RHH 分数。\n")

    print(f"[Saved] scores -> {OUT_CSV}")
    print(f"[Saved] metrics -> {METRICS_TXT}")

if __name__ == "__main__":
    main()
