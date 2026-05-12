from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_CLIENT_FILES, FEATURE_COLUMNS, TARGET_COLUMN


@dataclass
class DatasetBundle:
    x_train_cl: np.ndarray
    y_train_cl: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    clients: list[np.ndarray]
    client_names: list[str]
    client_sizes: np.ndarray


def _read_xy(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    x = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").fillna(0).astype(int).to_numpy()
    return x, y


def _client_files(fl_dir: Path) -> list[Path]:
    files = [fl_dir / name for name in DEFAULT_CLIENT_FILES if (fl_dir / name).exists()]
    if files:
        return files
    excluded = {"trainData_cleaned.csv", "valData_cleaned.csv", "valData_gmm_density.csv"}
    return sorted(p for p in fl_dir.glob("*.csv") if p.name not in excluded)


def load_chuc_data(data_root: Path) -> DatasetBundle:
    cl_dir = data_root / "CLData"
    fl_dir = data_root / "FLData"
    train_x_df, y_train_cl = _read_xy(cl_dir / "trainData_cleaned.csv")
    val_x_df, y_val = _read_xy(cl_dir / "valData_cleaned.csv")

    client_frames: list[pd.DataFrame] = []
    client_names: list[str] = []
    for path in _client_files(fl_dir):
        x_df, _ = _read_xy(path)
        client_frames.append(x_df)
        client_names.append(path.stem)

    if not client_frames:
        raise ValueError(f"No client CSV files found in {fl_dir}")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train_cl = scaler.fit_transform(imputer.fit_transform(train_x_df)).astype(np.float32)
    x_val = scaler.transform(imputer.transform(val_x_df)).astype(np.float32)
    clients = [scaler.transform(imputer.transform(df)).astype(np.float32) for df in client_frames]
    client_sizes = np.asarray([len(x) for x in clients], dtype=np.float64)

    return DatasetBundle(
        x_train_cl=x_train_cl,
        y_train_cl=y_train_cl,
        x_val=x_val,
        y_val=y_val,
        clients=clients,
        client_names=client_names,
        client_sizes=client_sizes,
    )
