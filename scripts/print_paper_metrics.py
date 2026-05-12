from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    gmm = pd.read_csv(
        ROOT / "paper_artifacts" / "gmm" / "results" / "CL_GMM_shared" / "eval_cl_vs_fl_gmm_calibrated.csv"
    )
    rhh = pd.read_csv(
        ROOT / "paper_artifacts" / "rhh" / "results" / "CL_RHH" / "rhh_fl_cl_advanced_with_calibration.csv"
    )
    emb = pd.read_csv(
        ROOT / "paper_artifacts" / "embedding" / "results" / "compare" / "cl_vs_flhe_metrics_both.csv"
    )

    print("\nFedRel-GMM")
    print(gmm.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nFedRel-RHH")
    cols = [
        "key",
        "raw_Spearman",
        "raw_Pearson",
        "raw_MAE",
        "raw_R2",
        "iso_Spearman",
        "iso_Pearson",
        "iso_MAE",
        "iso_R2",
    ]
    print(rhh[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nFedRel-Emb")
    print(emb.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
