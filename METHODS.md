# Method-to-Code Map

This package keeps two levels of code.

1. `scripts/run_all.py` recomputes the manuscript metrics from preserved CL/FL reliability-score artifacts.
2. `fedrel/` and `scripts/run_compact_demo.py` provide a compact implementation intended for readers.
3. `paper_artifacts/` preserves the original scripts and saved outputs used to verify the manuscript tables.

## FedRel-GMM

Compact implementation:

- `fedrel/gmm.py`
- `scripts/run_compact_demo.py`

Paper artifacts:

- `paper_artifacts/gmm/code/compute_gmm.py`
- `paper_artifacts/gmm/code/compute_gmm_fixed.py`
- `paper_artifacts/gmm/code/FLGMM.py`
- `paper_artifacts/gmm/code/compare_cl_fl_gmm.py`
- `paper_artifacts/gmm/results/CL_GMM_shared/eval_cl_vs_fl_gmm_calibrated.csv`
- `scripts/run_all.py` recomputes these metrics from CL/FL GMM reliability score CSV files.

## FedRel-RHH

Compact implementation:

- `fedrel/rhh.py`
- `scripts/run_compact_demo.py`

Paper artifacts:

- `paper_artifacts/rhh/code/compute_rhh_cl_advanced.py`
- `paper_artifacts/rhh/code/run_rhh_end_to_end.py`
- `paper_artifacts/rhh/code/compare_fl_cl_advanced_with_calibration.py`
- `paper_artifacts/rhh/results/CL_RHH/rhh_fl_cl_advanced_with_calibration.csv`
- `scripts/run_all.py` recomputes these metrics from the CL/FL RHH NPZ score files.

## FedRel-Emb

Compact implementation:

- `fedrel/embedding.py`
- `scripts/run_compact_demo.py`

Paper artifacts:

- `paper_artifacts/embedding/code/CL-embedding/run_cl_embedding.py`
- `paper_artifacts/embedding/code/FL-HE-embedding/run_he_reliability.py`
- `paper_artifacts/embedding/code/compare_cl_vs_fl_he_embedding.py`
- `paper_artifacts/embedding/results/compare/cl_vs_flhe_metrics_both.csv`
- `scripts/run_all.py` recomputes these metrics from the CL and FL embedding reliability CSV files.

## Evaluation

All methods are evaluated by comparing FL scores against the corresponding CL reference scores with:

- Spearman correlation
- Pearson correlation
- MAE
- R2

The paper artifacts also include polynomial and isotonic calibration outputs for GMM and RHH.
