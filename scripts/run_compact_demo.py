from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fedrel.calibration import isotonic_calibrate, polynomial_calibrate
from fedrel.config import ExperimentConfig
from fedrel.data import load_chuc_data
from fedrel.embedding import cl_embedding_scores, fed_embedding_scores
from fedrel.gmm import fit_cl_gmm, fit_fed_gmm_mixture, score_cl_gmm, score_diag_gmm
from fedrel.metrics import metrics_frame
from fedrel.rhh import fed_rhh_scores, rhh_scores


def _with_calibration(method: str, reference, raw, degree: int) -> pd.DataFrame:
    rows = [
        ("raw", raw),
        (f"polynomial_deg{degree}", polynomial_calibrate(raw, reference, degree)),
        ("isotonic", isotonic_calibrate(raw, reference)),
    ]
    return metrics_frame(method, rows, reference)


def run(config: ExperimentConfig) -> pd.DataFrame:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    score_dir = config.output_dir / "scores"
    score_dir.mkdir(exist_ok=True)

    data = load_chuc_data(config.data_root)
    summary = []

    cl_gmm = fit_cl_gmm(data.x_train_cl, config.gmm_components, config.seed)
    gmm_ref = score_cl_gmm(cl_gmm, data.x_val)
    fed_weights, fed_means, fed_vars = fit_fed_gmm_mixture(data.clients, config.gmm_components, config.seed)
    gmm_fed = score_diag_gmm(data.x_val, fed_weights, fed_means, fed_vars)
    summary.append(_with_calibration("FedRel-GMM", gmm_ref, gmm_fed, config.calibration_degree))
    pd.DataFrame({"cl_gmm": gmm_ref, "fedrel_gmm": gmm_fed}).to_csv(score_dir / "gmm_scores.csv", index=False)

    rhh_ref = rhh_scores(
        data.x_train_cl,
        data.x_val,
        bits=config.rhh_bits,
        neighbors=config.rhh_neighbors,
        seed=config.seed,
        alpha=config.rhh_kernel_alpha,
    )
    rhh_fed = fed_rhh_scores(
        data.clients,
        data.x_val,
        bits=config.rhh_bits,
        neighbors=config.rhh_neighbors,
        seed=config.seed,
        alpha=config.rhh_kernel_alpha,
    )
    for key in rhh_ref:
        method = f"FedRel-RHH:{key}"
        summary.append(_with_calibration(method, rhh_ref[key], rhh_fed[key], config.calibration_degree))
    pd.DataFrame({f"cl_{k}": v for k, v in rhh_ref.items()} | {f"fed_{k}": v for k, v in rhh_fed.items()}).to_csv(
        score_dir / "rhh_scores.csv",
        index=False,
    )

    emb_ref = cl_embedding_scores(
        data.x_train_cl,
        data.x_val,
        config.embedding_dim,
        config.embedding_neighbors,
        config.seed,
    )
    emb_fed = fed_embedding_scores(
        data.clients,
        data.x_val,
        config.embedding_dim,
        config.embedding_neighbors,
        config.seed,
    )
    summary.append(_with_calibration("FedRel-Emb:drifted_knn", emb_ref, emb_fed, config.calibration_degree))
    pd.DataFrame({"cl_embedding": emb_ref, "fedrel_embedding": emb_fed}).to_csv(
        score_dir / "embedding_scores.csv",
        index=False,
    )

    result = pd.concat(summary, ignore_index=True)
    result.to_csv(config.output_dir / "metrics_summary.csv", index=False)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run clean FedRel reliability-transfer experiments.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gmm-components", type=int, default=16)
    parser.add_argument("--rhh-bits", type=int, default=256)
    parser.add_argument("--rhh-neighbors", type=int, default=20)
    parser.add_argument("--embedding-dim", type=int, default=8)
    parser.add_argument("--embedding-neighbors", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        data_root=args.data_root,
        output_dir=args.output_dir,
        seed=args.seed,
        gmm_components=args.gmm_components,
        rhh_bits=args.rhh_bits,
        rhh_neighbors=args.rhh_neighbors,
        embedding_dim=args.embedding_dim,
        embedding_neighbors=args.embedding_neighbors,
    )
    result = run(config)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
