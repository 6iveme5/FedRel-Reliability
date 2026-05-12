# -*- coding: utf-8 -*-
"""
Run FL-GMM with two profiles and export compute/comm complexity:
- Profile A: k=2,  d=14
- Profile B: k=16, d=16
For each profile:
  * Read client CSVs from Data/FLData
  * Fit global StandardScaler (current implementation: centralized fit)
  * Train per-client GMM, align components, aggregate to global GMM
  * Score train/val, export 0-1 normalized reliability
  * Estimate computation & communication complexity
  * Save JSON/CSV under shared/FL_GMM_k{K}_d{D}/

You can also run a single custom profile via CLI.
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.mixture._gaussian_mixture import _compute_precision_cholesky
from scipy.optimize import linear_sum_assignment
import joblib


# ======== Default paths & clients ========
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(os.path.dirname(CURRENT_DIR), 'Data')
FLDATA_DIR  = os.path.join(DATA_DIR, 'FLData')
CLDATA_DIR  = os.path.join(DATA_DIR, 'CLData')
SHARED_DIR  = os.path.join(CURRENT_DIR, "shared")
os.makedirs(SHARED_DIR, exist_ok=True)

CLIENT_CSVS = [
    "2ª_MOSSORÓ.csv", "5ª_SANTA_CRUZ.csv", "7ª_METROPOLITANA.csv", "4ª_CAICÓ.csv",
    "3ª_JOÃO_CAMARA.csv", "8ª_AÇU.csv", "1ª_SÃO_JOSÉ_DE_MIPIBU.csv", "6ª_PAU_DOS_FERROS.csv"
]

# A stable 14-col set you already use in FL
FEATURES_14 = [
    'patientGender', 'patientAge', 'glasgowScale', 'hematocrit', 'hemoglobin',
    'leucocitos', 'lymphocytes', 'urea', 'creatinine', 'platelets', 'diuresis',
    'SBP', 'DBP', 'glasgowScale_missing'
]

# If d=16 is requested, we will auto-extend from numeric columns found in data if needed.


# ======== Complexity helpers ========
def _per_iter_cost_local(n, d, k, covariance_type):
    if covariance_type == 'full':
        return 2 * n * k * (d ** 2) + k * (d ** 3)
    elif covariance_type == 'diag':
        return 2 * n * k * d
    else:
        raise ValueError("covariance_type must be 'full' or 'diag'.")

def _score_ops(n, d, k, covariance_type):
    if covariance_type == 'full':
        return n * k * (d ** 2)
    elif covariance_type == 'diag':
        return n * k * d
    else:
        raise ValueError("covariance_type must be 'full' or 'diag'.")

def _align_ops(k, d):
    # cost matrix O(k^2 d) + Hungarian O(k^3)
    return k * k * d + k ** 3

def _aggregate_ops(C, k, d, covariance_type):
    if covariance_type == 'full':
        return C * k * (d ** 2)
    elif covariance_type == 'diag':
        return C * k * d
    else:
        raise ValueError("covariance_type must be 'full' or 'diag'.")

def _human_ops(n_ops: int):
    if n_ops >= 10**9:
        return f"{n_ops/1e9:.3f} GOp"
    elif n_ops >= 10**6:
        return f"{n_ops/1e6:.3f} MOp"
    elif n_ops >= 10**3:
        return f"{n_ops/1e3:.3f} KOp"
    return str(n_ops)

def estimate_gmm_param_count(n_components, n_features, cov_type='full'):
    if cov_type == 'full':
        cov_elems = n_features * n_features
    elif cov_type == 'diag':
        cov_elems = n_features
    else:
        raise ValueError("cov_type must be 'full' or 'diag'.")
    weights = n_components
    means   = n_components * n_features
    covs    = n_components * cov_elems
    return weights + means + covs

def float_bytes(dtype_name):
    return 8 if str(dtype_name).lower() == 'float64' else 4


# ======== Data helpers ========
def load_client_matrix_list(client_csvs, feature_cols):
    """Load matrices (dropna) for listed clients, return list of np.ndarray and sample counts."""
    mats = []
    ns = []
    missing = []
    for csv_file in client_csvs:
        fpath = os.path.join(FLDATA_DIR, csv_file)
        if not os.path.exists(fpath):
            missing.append(csv_file)
            continue
        df = pd.read_csv(fpath)
        # ensure columns exist
        for c in feature_cols:
            if c not in df.columns:
                raise RuntimeError(f"列缺失: {c} in {csv_file}")
        X = df[feature_cols].astype(float).dropna().values
        if X.shape[0] == 0:
            continue
        mats.append(X)
        ns.append(X.shape[0])
    if not mats:
        raise RuntimeError("未读取到任何客户端训练数据。")
    return mats, ns, missing

def auto_select_numeric_features(target_d, prefer_list=None):
    """
    Auto-discover numeric columns across clients; return a stable feature list of length target_d.
    prefer_list: columns to keep first if present.
    """
    # Collect numeric columns occurrence counts
    counter = {}
    sample_path = None
    for csv in CLIENT_CSVS:
        fpath = os.path.join(FLDATA_DIR, csv)
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for c in num_cols:
            counter[c] = counter.get(c, 0) + 1
        if sample_path is None:
            sample_path = fpath

    if not counter:
        raise RuntimeError("没有发现数值列，无法自动选择特征。")

    # Start from prefer_list order if provided and exists
    ordered = []
    if prefer_list:
        for c in prefer_list:
            if c in counter and c not in ordered:
                ordered.append(c)

    # Fill remaining by descending occurrence, then by name
    rest = [c for c in counter.keys() if c not in ordered]
    rest.sort(key=lambda x: (-counter[x], x))
    ordered.extend(rest)

    if len(ordered) < target_d:
        raise RuntimeError(f"可用的数值列不足 {target_d}，仅找到 {len(ordered)} 列。")

    return ordered[:target_d]


# ======== Core run for one profile ========
def run_single_profile(k, d, cov_type='full', dtype_transmit='float64',
                       seed=42, reg_covar=1e-6, max_iter=200,
                       profile_name=None):
    """
    Run a single FL-GMM profile and export artifacts and complexity.
    Returns a dict with summary fields for cross-profile table.
    """
    # Choose features
    if d == 14:
        feature_cols = FEATURES_14
    else:
        # Try to extend FEATURES_14 to reach d using auto discovery
        feature_cols = auto_select_numeric_features(d, prefer_list=FEATURES_14)

    # Make output dir
    subdir = f"FL_GMM_k{k}_d{d}" if profile_name is None else profile_name
    OUT_DIR = os.path.join(SHARED_DIR, subdir)
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) Load clients
    client_X, client_ns, missing = load_client_matrix_list(CLIENT_CSVS, feature_cols)
    all_train = np.concatenate(client_X, axis=0)
    C = len(client_X)

    # 2) Fit scaler (centralized fit)
    scaler = StandardScaler().fit(all_train)
    joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))

    # 3) Local GMMs
    gmms = []
    iters_each = []
    for X in client_X:
        Xs = scaler.transform(X)
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=cov_type,
            reg_covar=reg_covar,
            random_state=seed,
            init_params='kmeans',
            max_iter=max_iter
        )
        gmm.fit(Xs)
        gmms.append(gmm)
        iters_each.append(int(getattr(gmm, "n_iter_", 0) or 0))
    print(f"[INFO] Profile k={k}, d={d} -> 训练 {len(gmms)} 个客户端 GMM")

    # 4) Align to reference client (Hungarian)
    ref_means = gmms[0].means_
    def align_to_ref(gmm, ref_means):
        cost = np.linalg.norm(gmm.means_[:, None, :] - ref_means[None, :, :], axis=2)
        row_ind, col_ind = linear_sum_assignment(cost)
        gmm.weights_     = gmm.weights_[row_ind]
        gmm.means_       = gmm.means_[row_ind]
        gmm.covariances_ = gmm.covariances_[row_ind]
        return gmm

    gmms_aligned = [gmms[0]] + [align_to_ref(g, ref_means) for g in gmms[1:]]

    # 5) Aggregate parameters (with mean-diff term)
    n_features = d
    client_ns = np.array(client_ns, dtype=np.float64)
    n_sum = int(client_ns.sum())

    agg_weights = np.zeros(k, dtype=np.float64)
    agg_means   = np.zeros((k, n_features), dtype=np.float64)
    agg_covs    = np.zeros((k, n_features, n_features), dtype=np.float64)

    for j in range(k):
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

    agg_gmm = GaussianMixture(n_components=k, covariance_type=cov_type, reg_covar=reg_covar)
    agg_gmm.weights_ = agg_weights
    agg_gmm.means_   = agg_means
    agg_gmm.covariances_ = agg_covs
    agg_gmm.precisions_cholesky_ = _compute_precision_cholesky(agg_covs, cov_type)
    agg_gmm.converged_ = True
    agg_gmm.n_iter_ = 0

    fed_model_path = os.path.join(OUT_DIR, 'fed_gmm_model.pkl')
    joblib.dump(agg_gmm, fed_model_path)

    # 6) Score train/val and export 0-1 reliability
    #    Train log-densities for MinMax fit
    train_logdens_all = []
    for X in client_X:
        Xs = scaler.transform(X)
        ld = agg_gmm.score_samples(Xs)
        train_logdens_all.append(ld)
    train_logdens_all = np.concatenate(train_logdens_all, axis=0).reshape(-1, 1)

    mm = MinMaxScaler().fit(train_logdens_all)
    train_rel = mm.transform(train_logdens_all).ravel()
    pd.DataFrame({"reliability": train_rel}).to_csv(os.path.join(OUT_DIR, "reliability_gmm_train.csv"), index=False)

    # Validation from CLData first, fallback to FLData
    val_path_cl = os.path.join(CLDATA_DIR, 'valData_cleaned.csv')
    val_path_fl = os.path.join(FLDATA_DIR, 'valData_cleaned.csv')
    VAL_PATH = val_path_cl if os.path.exists(val_path_cl) else val_path_fl

    df_val = pd.read_csv(VAL_PATH)
    for c in feature_cols:
        if c not in df_val.columns:
            raise RuntimeError(f"验证集缺少列: {c}")
    X_val = df_val[feature_cols].astype(float).dropna().values
    val_logdens = agg_gmm.score_samples(scaler.transform(X_val)).reshape(-1, 1)
    val_rel = mm.transform(val_logdens).ravel()
    pd.DataFrame({"reliability": val_rel}).to_csv(os.path.join(OUT_DIR, "reliability_gmm_val.csv"), index=False)

    # 7) Complexity estimation
    # preprocess: fit + transform across all samples
    preprocess_ops = 2 * n_sum * d

    # local training
    training_ops = 0
    training_detail_rows = []
    for idx, (n_i, I_i) in enumerate(zip(client_ns.tolist(), iters_each), start=1):
        per_iter = _per_iter_cost_local(int(n_i), d, k, cov_type)
        ops_i = I_i * per_iter
        training_ops += ops_i
        training_detail_rows.append({
            "client": idx,
            "n_samples": int(n_i),
            "iters": int(I_i),
            "approx_ops": int(ops_i)
        })

    align_ops_total = 0
    for _ in range(C-1):
        align_ops_total += _align_ops(k, d)
    aggregate_ops_total = _aggregate_ops(C, k, d, cov_type)

    score_train_ops = _score_ops(n_sum, d, k, cov_type)
    score_val_ops   = _score_ops(X_val.shape[0], d, k, cov_type)
    scoring_ops = score_train_ops + score_val_ops

    total_ops = int(preprocess_ops + training_ops + align_ops_total + aggregate_ops_total + scoring_ops)

    # 8) Communication estimation
    param_count = estimate_gmm_param_count(k, d, cov_type)
    b_each = float_bytes(dtype_transmit)
    upload_per_client_bytes = param_count * b_each
    upload_total_bytes = upload_per_client_bytes * C
    download_gmm_per_client_bytes = param_count * b_each
    download_scaler_per_client_bytes = (2 * d) * b_each
    download_total_bytes = C * (download_gmm_per_client_bytes + download_scaler_per_client_bytes)

    # 9) Save JSON/CSV
    summary = {
        "timestamp": datetime.now().isoformat(timespec='seconds'),
        "settings": {
            "profile": subdir,
            "n_clients": C,
            "n_sum": n_sum,
            "n_val": int(X_val.shape[0]),
            "d": d,
            "k": k,
            "covariance_type": cov_type,
            "reg_covar": reg_covar,
            "max_iter": max_iter,
            "dtype_transmit": dtype_transmit,
            "feature_cols": feature_cols
        },
        "paths": {
            "output_dir": OUT_DIR,
            "fed_model": str(fed_model_path),
            "reliability_train_csv": os.path.join(OUT_DIR, "reliability_gmm_train.csv"),
            "reliability_val_csv": os.path.join(OUT_DIR, "reliability_gmm_val.csv")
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

    json_path = os.path.join(OUT_DIR, "run_summary_fl_gmm.json")
    Path(json_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # detail CSV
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

    df_out = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "complexity_breakdown_fl_gmm.csv")
    df_out.to_csv(csv_path, index=False)

    # Console prints
    print(f"[SAVED] {json_path}")
    print(f"[SAVED] {csv_path}")
    print(f"[INFO] Profile {subdir} COMPLEXITY:", summary["complexity"]["human_readable"])
    print(f"[INFO] Profile {subdir} COMM:", summary["communication"]["human_readable"])

    # Return brief line for cross-profile summary
    return {
        "profile": subdir,
        "k": k,
        "d": d,
        "cov": cov_type,
        "n_clients": C,
        "n_sum": n_sum,
        "n_val": int(X_val.shape[0]),
        "ops_total": summary["complexity"]["total_ops"],
        "ops_total_h": summary["complexity"]["human_readable"]["total"],
        "ops_train_h": summary["complexity"]["human_readable"]["training"],
        "upload_client": summary["communication"]["human_readable"]["upload_per_client"],
        "upload_total": summary["communication"]["human_readable"]["upload_total"],
        "download_client": summary["communication"]["human_readable"]["download_per_client"],
        "download_total": summary["communication"]["human_readable"]["download_total"],
        "output_dir": OUT_DIR
    }


# ======== CLI and main ========
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=str, default="both",
                        choices=["both", "single"],
                        help="Run both default profiles or a single custom one.")
    parser.add_argument("--k", type=int, default=2, help="If --profile single, use this k.")
    parser.add_argument("--d", type=int, default=14, help="If --profile single, use this d.")
    parser.add_argument("--cov", type=str, default="full", choices=["full", "diag"])
    parser.add_argument("--dtype", type=str, default="float64", choices=["float64", "float32"])
    parser.add_argument("--max_iter", type=int, default=200)
    parser.add_argument("--reg_covar", type=float, default=1e-6)
    args = parser.parse_args()

    summaries = []

    if args.profile == "both":
        # Profile A: (k=2, d=14)
        s1 = run_single_profile(
            k=2, d=14, cov_type=args.cov, dtype_transmit=args.dtype,
            max_iter=args.max_iter, reg_covar=args.reg_covar,
            profile_name="FL_GMM_k2_d14"
        )
        summaries.append(s1)
        # Profile B: (k=16, d=16)
        s2 = run_single_profile(
            k=16, d=16, cov_type=args.cov, dtype_transmit=args.dtype,
            max_iter=args.max_iter, reg_covar=args.reg_covar,
            profile_name="FL_GMM_k16_d16"
        )
        summaries.append(s2)
    else:
        s = run_single_profile(
            k=args.k, d=args.d, cov_type=args.cov, dtype_transmit=args.dtype,
            max_iter=args.max_iter, reg_covar=args.reg_covar
        )
        summaries.append(s)

    # Export cross-profile summary
    df_sum = pd.DataFrame(summaries)
    out_path = os.path.join(SHARED_DIR, "fl_gmm_profiles_summary.csv")
    df_sum.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path}")
    print("\n[SUMMARY TABLE]")
    print(df_sum[["profile","k","d","cov","ops_total_h","ops_train_h","upload_client","download_client"]])


if __name__ == "__main__":
    main()
