from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score


def minmax01(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - lo) / (hi - lo)


def safe_corr(kind: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    fn = spearmanr if kind == "spearman" else pearsonr
    return float(fn(y_true, y_pred)[0])


def alignment_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    return {
        "spearman": safe_corr("spearman", reference, candidate),
        "pearson": safe_corr("pearson", reference, candidate),
        "mae": float(mean_absolute_error(reference, candidate)),
        "r2": float(r2_score(reference, candidate)),
    }


def metrics_frame(method: str, rows: list[tuple[str, np.ndarray]], reference: np.ndarray) -> pd.DataFrame:
    records = []
    for setting, scores in rows:
        rec = {"method": method, "setting": setting}
        rec.update(alignment_metrics(reference, scores))
        records.append(rec)
    return pd.DataFrame.from_records(records)
