# Paper Results Map

This file maps the manuscript claims to the result files preserved in `paper_artifacts/`.

## FedRel-GMM

Result file:

```text
paper_artifacts/gmm/results/CL_GMM_shared/eval_cl_vs_fl_gmm_calibrated.csv
```

Key values:

| Setting | Spearman | Pearson | MAE | R2 |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0.8364 | 0.8474 | 0.3101 | -2.5248 |
| Poly3 | 0.8364 | 0.9003 | 0.0526 | 0.8105 |
| Isotonic | 0.8413 | 0.9155 | 0.0499 | 0.8381 |

Interpretation: the federated GMM preserves the CL reliability trend well, and calibration mostly corrects scale bias.

## FedRel-RHH

Result file:

```text
paper_artifacts/rhh/results/CL_RHH/rhh_fl_cl_advanced_with_calibration.csv
```

Most relevant indicators:

| Key | Setting | Spearman | Pearson | MAE | R2 |
| --- | --- | ---: | ---: | ---: | ---: |
| `s_knn_global` | Raw | 0.8253 | 0.8175 | 1.2897 | -288.4281 |
| `s_knn_global` | Isotonic | 0.8292 | 0.8254 | 0.0318 | 0.6814 |
| `s_nn_global` | Isotonic | 0.7531 | 0.7699 | 0.0429 | 0.5927 |
| `s_kernel_global` | Isotonic | 0.7263 | 0.7738 | 0.0013 | 0.5988 |

`s_count_global` and `s_count_adapt_global` are near-constant in the centralized setting, so their correlation values are not meaningful. The result file preserves them because they are discussed in the paper.

Interpretation: RHH preserves neighborhood-based reliability trends, especially the kNN score. Calibration improves numerical agreement.

## FedRel-Emb

Result file:

```text
paper_artifacts/embedding/results/compare/cl_vs_flhe_metrics_both.csv
```

Key values:

| Score | Spearman | Pearson | MAE | R2 |
| --- | ---: | ---: | ---: | ---: |
| `reliability_meanexp` | 0.0291 | 0.0160 | 0.1202 | -0.9210 |
| `reliability_kernel` | 0.0298 | 0.0084 | 0.0412 | -0.9574 |

Interpretation: the embedding-based estimator does not preserve CL reliability behavior in FL. This is the negative result reported in the manuscript.

## Notes

- `scripts/run_all.py` recomputes these paper metrics from the preserved CL/FL score artifacts and writes a difference check to `outputs/reproduction_check_against_saved.csv`.
- `paper_artifacts/` contains original result-producing scripts and saved outputs. These files are retained for traceability.
- `fedrel/` and `scripts/run_compact_demo.py` provide a compact, easier-to-read implementation path for readers.
- Near-constant RHH count indicators are marked as non-critical in the reproduction check because their correlation/R2 values are degenerate and not used as evidence for the paper conclusion.
- The embedding artifact labeled FL-HE uses the saved experiment outputs. Some scripts include a simulated/plain distance path for HE-style evaluation, so claims about real encrypted execution should be tied to the exact script used.
