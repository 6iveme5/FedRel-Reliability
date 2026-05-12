from dataclasses import dataclass
from pathlib import Path


FEATURE_COLUMNS = [
    "patientGender",
    "patientAge",
    "glasgowScale",
    "hematocrit",
    "hemoglobin",
    "leucocitos",
    "lymphocytes",
    "urea",
    "creatinine",
    "platelets",
    "diuresis",
    "SBP",
    "DBP",
    "glasgowScale_missing",
]

TARGET_COLUMN = "outcomeType"

DEFAULT_CLIENT_FILES = [
    "1ª_SÃO_JOSÉ_DE_MIPIBU.csv",
    "2ª_MOSSORÓ.csv",
    "3ª_JOÃO_CAMARA.csv",
    "4ª_CAICÓ.csv",
    "5ª_SANTA_CRUZ.csv",
    "6ª_PAU_DOS_FERROS.csv",
    "7ª_METROPOLITANA.csv",
    "8ª_AÇU.csv",
]


@dataclass(frozen=True)
class ExperimentConfig:
    data_root: Path
    output_dir: Path
    seed: int = 42
    gmm_components: int = 16
    rhh_bits: int = 256
    rhh_neighbors: int = 20
    rhh_kernel_alpha: float | None = None
    embedding_dim: int = 8
    embedding_neighbors: int = 20
    calibration_degree: int = 3
