# Cross-screen generalization of cancer drug-response models

CMU 02-718 Computational Medicine final project.

Cancer cell lines can differ in how they respond to the same drug. We test whether models trained on GDSC2 can predict those differences in the independent CTRPv2 screen. We also test whether correctly matched gene expression improves prediction and whether a learned molecular graph improves on a fixed fingerprint.

## Start here

- **Inspect the results.** Start with the [model comparison](reports/model_comparison/README.md), [expression controls](reports/expression_controls/README.md), and [matched transfer analysis](reports/matched_transfer/README.md). Their tables and figures are committed.
- **Generate the report figures.** Run `python scripts/plot_report_figures.py --out report_figures` in the model environment. [Figure setup and outputs](docs/reproduction.md#generate-the-report-figures)
- **Prepare the data.** The [preprocessing guide](preprocessing/README.md) shows how to verify the team's existing bundle or rebuild it from the pinned public archives.
- **Reproduce the analysis.** The [reproduction guide](docs/reproduction.md) covers the two Python 3.12 environments, the training order, and the commands for regenerating results from saved predictions.

## Data and evaluation

An observation is one cell line exposed to one compound in one screen. The continuous target is `ln(IC50 / 1 µM)`, computed from a fitted dose–response curve. Lower values indicate greater sensitivity. Both screens use the same baseline RNA-seq expression source. Drug inputs are 2,048-bit Morgan fingerprints or atom–bond graphs. See the [data dictionary and cohort definitions](docs/data.md).

| Cohort | Cells | Drugs | Responses | Role |
|---|---:|---:|---:|---|
| GDSC2 train | 427 | 246 | 35,095 | Model fitting and expression preprocessing |
| GDSC2 validation | 76 | 242 | 6,183 | Settings and checkpoint selection |
| GDSC2 test | 126 | 244 | 10,168 | Held-out internal evaluation |
| CTRPv2 held-out shared | 116 | 87 | 5,759 | GDSC2 test cells remeasured in CTRPv2 |
| CTRPv2 naturally new | 256 | 87 | 12,153 | Cells absent from the GDSC2 source table |

Each cell line stays within one GDSC2 split. Gene selection and scaling use only the unique GDSC2 training cells. Internal test and external responses are scored after model selection. External scoring is restricted to drugs represented in training.

We compute RMSE and Spearman correlation across cell lines **within each drug**, then average across drugs with equal weights. The primary scoring panels require at least 50 training cells and 30 evaluation cells per drug. The resulting panels contain 134, 65, and 71 drugs for the three evaluation groups.

## Models and controls

| Model | Role |
|---|---|
| [Drug mean](reports/drug_mean/README.md) | Training mean per drug, an absolute-error reference |
| [Ridge](docs/ridge.md) | Linear model on expression and Morgan fingerprints |
| [XGBoost](docs/xgboost.md) | Nonlinear tree ensemble on the same inputs |
| [Fingerprint MLP](docs/mlp.md) | Learns separate cell and fingerprint embeddings |
| [Molecular GNN](docs/gnn.md) | Uses an atom–bond graph encoder with the same expression encoder and prediction head architecture as the MLP |

The [expression controls](reports/expression_controls/README.md) retrain the MLP with fingerprints alone or with whole expression profiles assigned to different cells within each cohort. These controls test the contribution of correctly matched expression.

## Main results

Values are macro RMSE. The stochastic models show the mean and sample SD across training seeds 608, 718, and 828. The drug mean and Ridge use one fit each.

| Evaluation group | Drug mean | Ridge | XGBoost | MLP | GNN |
|---|---:|---:|---:|---:|---:|
| GDSC2 test | 1.2017 | 1.1323 | 1.0557 ± 0.0052 | 1.0694 ± 0.0022 | 1.1077 ± 0.0085 |
| CTRPv2 held-out shared | 1.8182 | 1.6682 | 1.6066 ± 0.0055 | 1.6297 ± 0.0072 | 1.6740 ± 0.0184 |
| CTRPv2 naturally new | 1.8752 | 1.7665 | 1.6737 ± 0.0013 | 1.7126 ± 0.0081 | 1.7798 ± 0.0195 |

XGBoost has the lowest mean RMSE in all three groups. The fingerprint MLP has lower mean RMSE than the GNN in all three groups and outperforms its expression controls. The [model comparison summary](reports/model_comparison/summary.csv) also reports Spearman.

On **2,298 identical held-out pairs across 41 drugs**, all evaluated fits have higher RMSE against CTRPv2 labels than against GDSC2 labels with the cell–drug pairs and predictions held fixed. The [matched transfer report](reports/matched_transfer/README.md) includes paired cell-line bootstrap intervals and agreement between the screens. The [drug-class analysis](reports/drug_class/README.md) is exploratory.

![Macro RMSE by model and evaluation group, with sample SD across training seeds for stochastic models](reports/model_comparison/macro_rmse_comparison.png)

## Repository organization

| Directory | Contents |
|---|---|
| [`preprocessing/`](preprocessing/README.md) | Source audit, bundle builder, and verifier |
| [`scripts/`](scripts/) | Data loading, fitting, evaluation, analyses, and figures |
| [`docs/`](docs/) | Data, method, and reproduction guides |
| [`reports/`](reports/) | Saved predictions, tables, and figures |
| [`metadata/`](metadata/README.md) | Drug annotations and source checksums |

The model scripts expect `data/shared_data_v1/`. The preprocessing guide gives the workflow for placing the frozen bundle there or building into that location from a clean checkout. Data, environments, and checkpoints are stored locally.

## Sources

- [GDSC resource](https://pubmed.ncbi.nlm.nih.gov/27397505/) and [CTRPv2 resource](https://pubmed.ncbi.nlm.nih.gov/26482930/).
- [DrEval benchmark](https://www.nature.com/articles/s41467-026-72903-w) and [pinned DrEval v46 data release](https://zenodo.org/records/21805736).
- [CurveCurator dose–response fitting](https://www.nature.com/articles/s41467-023-43696-z).
