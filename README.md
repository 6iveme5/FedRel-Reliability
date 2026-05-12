# FedRel Reliability Transfer

Clean code and paper artifacts for **From Centralized Learning to Federated Setting: Keeping Reliability on Track**.

The project studies whether point-wise reliability estimators preserve their centralized-learning (CL) behavior after being adapted to federated learning (FL). The CL estimator is used as the method-specific reference baseline, and the FL estimator is evaluated against it with Spearman correlation, Pearson correlation, MAE, and R2.

## Methods

- `FedRel-GMM`: density-based reliability from Gaussian mixture models.
- `FedRel-RHH`: distance-preserving neighborhood reliability from random hyperplane hashing.
- `FedRel-Emb`: embedding-space kNN reliability, included as the negative-transfer result.

## Repository Layout

```text
fedrel/                 Compact implementation of the three methods.
scripts/run_all.py      Single entry point for the compact reproducibility run.
data/                   Cleaned CHUC CL/FL CSV files used by the compact run.
paper_artifacts/        Original scripts and result files used for the paper tables.
  gmm/
  rhh/
  embedding/
PAPER_RESULTS.md        Mapping between paper results and files in this package.
METHODS.md              Method-to-code map for the compact implementation.
```

Exploratory baselines, IDE metadata, virtual environments, caches, and unrelated intermediate experiments were intentionally excluded from this paper-attachment version.

## Quick Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Recompute the paper metrics from the saved CL/FL reliability-score artifacts:

```bash
python scripts/run_all.py --output-dir outputs
```

This is the command readers should use to verify the manuscript numbers. It writes:

```text
outputs/paper_metrics_recomputed.csv
outputs/reproduction_check_against_saved.csv
```

`run_all.py` also checks the recomputed values against the saved paper result files. The critical metrics match within floating-point precision. Near-constant RHH count indicators are retained but marked as non-critical because their correlations/R2 are degenerate, as discussed in the manuscript.

For a compact readable demo implementation, run:

```bash
python scripts/run_compact_demo.py --data-root data --output-dir outputs_demo
```

The demo shows the method logic but is not the source of the manuscript table values.

## Paper Artifacts

The exact result files already used to check the manuscript are kept under `paper_artifacts/`. These are the files to use when verifying the reported tables:

- GMM: `paper_artifacts/gmm/results/CL_GMM_shared/eval_cl_vs_fl_gmm_calibrated.csv`
- RHH: `paper_artifacts/rhh/results/CL_RHH/rhh_fl_cl_advanced_with_calibration.csv`
- Embedding: `paper_artifacts/embedding/results/compare/cl_vs_flhe_metrics_both.csv`

See `PAPER_RESULTS.md` for the key numbers and file mapping.
