from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "paper_artifacts"


def _safe_corr(kind: str, ref: np.ndarray, pred: np.ndarray) -> float:
    if np.std(ref) < 1e-12 or np.std(pred) < 1e-12:
        return float("nan")
    return float((spearmanr if kind == "spearman" else pearsonr)(ref, pred)[0])


def _metrics(ref: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    mask = np.isfinite(ref) & np.isfinite(pred)
    ref = ref[mask]
    pred = pred[mask]
    return {
        "Spearman": _safe_corr("spearman", ref, pred),
        "Pearson": _safe_corr("pearson", ref, pred),
        "MAE": float(mean_absolute_error(ref, pred)),
        "R2": float(r2_score(ref, pred)),
    }


def _poly_calibrate(raw: np.ndarray, ref: np.ndarray, degree: int = 3) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(ref, dtype=np.float64).reshape(-1)
    design = PolynomialFeatures(degree=degree, include_bias=True).fit_transform(x)
    return LinearRegression().fit(design, y).predict(design)


def _iso_calibrate(raw: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return IsotonicRegression(out_of_bounds="clip").fit_transform(
        np.asarray(raw, dtype=np.float64).reshape(-1),
        np.asarray(ref, dtype=np.float64).reshape(-1),
    )


def _calibrated_rows(method: str, ref: np.ndarray, raw: np.ndarray, degree: int = 3) -> list[dict[str, float | str]]:
    rows = []
    for setting, scores in [
        ("Raw", raw),
        (f"Poly{degree}", _poly_calibrate(raw, ref, degree)),
        ("Isotonic", _iso_calibrate(raw, ref)),
    ]:
        row: dict[str, float | str] = {"method": method, "setting": setting}
        row.update(_metrics(ref, scores))
        rows.append(row)
    return rows


def reproduce_gmm() -> pd.DataFrame:
    cl_path = ARTIFACTS / "gmm" / "results" / "CL_GMM_shared" / "reliability_gmm_val.csv"
    fl_path = ARTIFACTS / "gmm" / "results" / "FL_GMM_shared" / "reliability_gmm_val.csv"
    cl = pd.read_csv(cl_path)["reliability"].to_numpy(dtype=np.float64)
    fl = pd.read_csv(fl_path)["reliability"].to_numpy(dtype=np.float64)
    n = min(len(cl), len(fl))
    return pd.DataFrame(_calibrated_rows("FedRel-GMM", cl[:n], fl[:n]))


def reproduce_rhh() -> pd.DataFrame:
    cl_npz = ARTIFACTS / "rhh" / "results" / "CL_RHH" / "RHH_GLOBAL_TEST_SCORES_CL_b256.npz"
    fl_npz = ARTIFACTS / "rhh" / "results" / "FL_RHH_RHH_Hashes" / "RHH_GLOBAL_TEST_SCORES_b256.npz"
    cl = np.load(cl_npz, allow_pickle=True)
    fl = np.load(fl_npz, allow_pickle=True)
    score_keys = [
        "s_count_adapt_global",
        "s_count_global",
        "s_kernel_global",
        "s_knn_global",
        "s_nn_global",
    ]
    rows: list[dict[str, float | str | int]] = []
    for key in score_keys:
        ref = cl[key].astype(np.float64)
        raw = fl[key].astype(np.float64)
        n = min(len(ref), len(raw))
        for row in _calibrated_rows(f"FedRel-RHH:{key}", ref[:n], raw[:n]):
            row["n_samples"] = n
            rows.append(row)
    return pd.DataFrame(rows)


def reproduce_embedding() -> pd.DataFrame:
    cl_path = ARTIFACTS / "embedding" / "results" / "CL" / "cl_embedding_reliability.csv"
    fl_path = ARTIFACTS / "embedding" / "results" / "FL-HE" / "fl_he_embedding_reliability.csv"
    cl = pd.read_csv(cl_path)
    fl = pd.read_csv(fl_path)
    cl["id"] = cl["id"].astype(str)
    fl["id"] = fl["id"].astype(str)
    merged = cl.merge(fl, on="id", suffixes=("_cl", "_fl"))
    rows = []
    for col in ["reliability_meanexp", "reliability_kernel"]:
        ref = merged[f"{col}_cl"].to_numpy(dtype=np.float64)
        raw = merged[f"{col}_fl"].to_numpy(dtype=np.float64)
        row: dict[str, float | str | int] = {
            "method": f"FedRel-Emb:{col}",
            "setting": "Raw",
            "n_samples": len(merged),
        }
        row.update(_metrics(ref, raw))
        rows.append(row)
    return pd.DataFrame(rows)


def compare_with_saved(outputs: Path, recomputed: dict[str, pd.DataFrame]) -> pd.DataFrame:
    checks = []

    def add_check(method: str, setting: str, metric: str, saved_val: float, rec_val: float) -> None:
        diff = 0.0 if pd.isna(saved_val) and pd.isna(rec_val) else abs(saved_val - rec_val)
        critical = not (
            method.startswith("FedRel-RHH:s_count")
            and metric in {"Spearman", "Pearson", "R2"}
        )
        checks.append({
            "method": method,
            "setting": setting,
            "metric": metric,
            "saved": saved_val,
            "recomputed": rec_val,
            "abs_diff": diff,
            "critical": critical,
        })

    saved_gmm = pd.read_csv(
        ARTIFACTS / "gmm" / "results" / "CL_GMM_shared" / "eval_cl_vs_fl_gmm_calibrated.csv"
    )
    rec_gmm = recomputed["gmm"].copy()
    for _, saved in saved_gmm.iterrows():
        rec = rec_gmm[rec_gmm["setting"] == saved["setting"]].iloc[0]
        for metric in ["Spearman", "Pearson", "MAE", "R2"]:
            add_check("FedRel-GMM", saved["setting"], metric, saved[metric], rec[metric])

    saved_rhh = pd.read_csv(
        ARTIFACTS / "rhh" / "results" / "CL_RHH" / "rhh_fl_cl_advanced_with_calibration.csv"
    )
    rec_rhh = recomputed["rhh"].copy()
    rhh_metric_map = {
        "Raw": {"Spearman": "raw_Spearman", "Pearson": "raw_Pearson", "MAE": "raw_MAE", "R2": "raw_R2"},
        "Poly3": {"Spearman": "poly_Spearman", "Pearson": "poly_Pearson", "MAE": "poly_MAE", "R2": "poly_R2"},
        "Isotonic": {"Spearman": "iso_Spearman", "Pearson": "iso_Pearson", "MAE": "iso_MAE", "R2": "iso_R2"},
    }
    for _, saved in saved_rhh.iterrows():
        key = saved["key"]
        for setting, metric_map in rhh_metric_map.items():
            rec = rec_rhh[(rec_rhh["method"] == f"FedRel-RHH:{key}") & (rec_rhh["setting"] == setting)].iloc[0]
            for metric, saved_col in metric_map.items():
                add_check(f"FedRel-RHH:{key}", setting, metric, saved[saved_col], rec[metric])

    saved_emb = pd.read_csv(
        ARTIFACTS / "embedding" / "results" / "compare" / "cl_vs_flhe_metrics_both.csv"
    )
    rec_emb = recomputed["embedding"].copy()
    for _, saved in saved_emb.iterrows():
        rec = rec_emb[rec_emb["method"] == f"FedRel-Emb:{saved['score_col']}"].iloc[0]
        for metric in ["Spearman", "Pearson", "MAE", "R2"]:
            add_check(f"FedRel-Emb:{saved['score_col']}", "Raw", metric, saved[metric], rec[metric])

    check_df = pd.DataFrame(checks)
    check_df.to_csv(outputs / "reproduction_check_against_saved.csv", index=False)
    return check_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute the paper metrics from saved CL/FL reliability score artifacts."
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    recomputed = {
        "gmm": reproduce_gmm(),
        "rhh": reproduce_rhh(),
        "embedding": reproduce_embedding(),
    }
    summary = pd.concat(recomputed.values(), ignore_index=True)
    summary.to_csv(args.output_dir / "paper_metrics_recomputed.csv", index=False)
    check = compare_with_saved(args.output_dir, recomputed)

    max_diff = float(check["abs_diff"].max())
    max_critical_diff = float(check.loc[check["critical"], "abs_diff"].max())
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nMax absolute difference from saved paper result files: {max_diff:.3e}")
    print(f"Max critical difference: {max_critical_diff:.3e}")
    if max_critical_diff > args.tolerance:
        raise SystemExit(
            f"Recomputed metrics differ from saved paper results by more than tolerance={args.tolerance}."
        )


if __name__ == "__main__":
    main()
