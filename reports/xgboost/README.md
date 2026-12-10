# XGBoost experiment and result files

Model 1b predicts log IC50 from the same 5,000 expression values and 2,048 Morgan fingerprint bits as Ridge. Its role, tree mechanism, equations, and tuning rationale are explained in [the model guide](../../docs/xgboost.md).

## Training protocol

All 35,095 GDSC2 training responses fit the models. The full 6,183-response GDSC2 validation table controls model selection and early stopping. The four candidates cross maximum depth **3 or 5** with minimum child weight **1 or 5**, using selection seed **718**.

| Fixed setting | Value |
|---|---|
| Objective and validation metric | Squared-error regression; overall response-row RMSE |
| Maximum boosting rounds | 3,000 |
| Early-stopping patience | 50 rounds without a new validation minimum |
| Learning rate | 0.05 |
| Row subsampling / feature subsampling per tree | 0.8 / 0.5 |
| L2 / L1 leaf-weight penalty | 1 / 0 |
| Tree construction | CPU histogram method; 128 bins |
| CPU threads and XGBoost version | 8; version 2.1.4 |
| Final training seeds | 608, 718, 828 |

The best validation candidate fixes depth and minimum child weight for all three seeds. Its seed-718 fit is reused, and the other two seeds are trained with the same settings and stopping rule. Each seed selects its own best validation iteration. No training-plus-validation refit is performed. Test and CTRPv2 response labels do not select settings.

The earlier experiment used a 1,000-round ceiling. All four candidates reached that ceiling and the selected best round was 997, motivating the extension to 3,000. The [initial experiment](initial_1000/README.md) preserves its original outputs and training script.

## Current results

The selected settings are **maximum depth 5 and minimum child weight 5**. The seed-718 fit selected **1,327 trees**, with validation RMSE **1.068784**, and stopped after **1,377 fitted rounds**. Extending the limit improved its validation RMSE from **1.074644** in the initial experiment. Three candidates stopped early; one shallow-tree candidate reached the 3,000-round ceiling.

### Four-candidate search (seed 718)

| Depth | Minimum child weight | Best rounds | Fitted rounds | Validation RMSE | Selected |
|---:|---:|---:|---:|---:|---|
| 3 | 1 | 2,973 | 3,000 | 1.069746 | No |
| 3 | 5 | 1,981 | 2,031 | 1.078730 | No |
| 5 | 1 | 1,283 | 1,333 | 1.070702 | No |
| 5 | 5 | 1,327 | 1,377 | 1.068784 | Yes |

### Selected configuration across seeds

| Seed | Best rounds | Fitted rounds | Validation RMSE |
|---:|---:|---:|---:|
| 608 | 1,259 | 1,309 | 1.070940 |
| 718 | 1,327 | 1,377 | 1.068784 |
| 828 | 1,563 | 1,613 | 1.066651 |

### Test and external performance

| Evaluation group | Drug-mean RMSE | Ridge RMSE | XGBoost RMSE (mean +/- SD) | XGBoost Spearman (mean +/- SD) |
|---|---:|---:|---:|---:|
| GDSC2 test | 1.2017 | 1.1323 | 1.0557 +/- 0.0052 | 0.4246 +/- 0.0061 |
| CTRPv2 held-out shared cells | 1.8182 | 1.6682 | 1.6066 +/- 0.0055 | 0.3990 +/- 0.0076 |
| CTRPv2 naturally new cells | 1.8752 | 1.7665 | 1.6737 +/- 0.0013 | 0.3960 +/- 0.0046 |

XGBoost has lower mean macro RMSE than drug-mean and Ridge in all three evaluation groups. Paired drug-bootstrap intervals for **18 of 18** seed/group/reference comparisons lie below zero; negative RMSE changes favor XGBoost. Full values are in [comparisons_by_seed.csv](comparisons_by_seed.csv).

The table averages separately evaluated metrics, with sample standard deviation across seeds. Per-seed drug-bootstrap confidence intervals are in [summary_by_seed.csv](summary_by_seed.csv).

![XGBoost validation learning curves](validation_curves.png)

Dots mark the best validation round. Panel B starts at round 500 to make late-round seed differences visible.

## Files

| File or folder | Contents |
|---|---|
| [validation_search.csv](validation_search.csv) | Four candidates' seed, depth, minimum child weight, best and fitted rounds, validation RMSE, runtime, and final selection flag |
| [validation_history.csv](validation_history.csv) | Validation RMSE at every fitted round for each candidate in the seed-718 search |
| [selected_config.json](selected_config.json) | Selected tree settings, fixed parameters, training seeds, and selection metric |
| [seed_details.csv](seed_details.csv) | Selected-configuration training details for each of the three seeds |
| [summary_by_seed.csv](summary_by_seed.csv) | Macro results and drug-bootstrap confidence intervals, separately for every seed and evaluation group |
| [stability_summary.csv](stability_summary.csv) | Metric means and sample standard deviations across the three seeds |
| [comparisons_by_seed.csv](comparisons_by_seed.csv) | Each seed's paired RMSE changes relative to drug-mean and Ridge |
| [validation_curves.png](validation_curves.png) | Full parameter-search curves and a late-round view of the selected configuration's three seeds; dots mark best rounds |
| [seed_608/](seed_608/), [seed_718/](seed_718/), [seed_828/](seed_828/) | Each seed's validation history, predictions, per-drug metrics, summary, and reference comparisons |
| [predictions.csv](predictions.csv) | Primary seed-718 observed and predicted responses for all 28,080 evaluation pairs |
| [per_drug.csv](per_drug.csv) | Primary seed-718 per-drug RMSE, Spearman, cell counts, and scoring eligibility |
| [summary.csv](summary.csv) | Primary seed-718 macro metrics and drug-bootstrap RMSE confidence intervals |
| [comparisons.csv](comparisons.csv) | Primary seed-718 paired comparisons against drug-mean and Ridge |
| [initial_1000/](initial_1000/) | Preserved initial experiment with its original 1,000-round training script |

The four primary seed-718 CSV files are identical to their counterparts in `seed_718/`. Keeping these paths also allows later models to read the same primary-reference files. Each seed folder contains:

- `validation_history.csv`: `round` and `validation_rmse`.
- `predictions.csv`: `dataset`, `pair_id`, `cell_id`, `drug_id`, `response`, `prediction`.
- `per_drug.csv`: `dataset`, `drug_id`, training/evaluation cell counts, response-pair count, `rmse`, `spearman`, and `included_in_summary`.
- `summary.csv`: evaluation group, eligible drug/pair counts, macro RMSE, its drug-bootstrap limits, and macro Spearman.
- `comparisons.csv`: seed, evaluation group, reference, drug count, reference macro RMSE, paired RMSE change, and bootstrap limits.

All round counts in CSV files start at 1. `best_rounds` is the validation-selected number of trees; `fitted_rounds` also includes later rounds spent waiting for early stopping. The saved estimator's `predict()` automatically uses its best iteration. Model files can therefore contain more trees than prediction uses.

## Metrics and uncertainty

All models use the same group-specific drug panels: at least 50 training cells and 30 cells in the relevant evaluation group. This gives 134 drugs internally, 65 in held-out shared cells, and 71 in naturally new cells. Training itself retains all 246 drugs. Macro RMSE and macro Spearman weight eligible drugs equally.

`stability_summary.csv` averages each seed's metrics and reports sample standard deviation with ddof=1. It is not the performance of an ensemble made by averaging predictions.

The per-seed 95% RMSE confidence intervals use 5,000 bootstrap resamples of eligible drugs and bootstrap seed 718. They describe variability across drugs for a fixed model. The standard deviation across training seeds instead describes training randomness on this fixed split.

In comparisons, `rmse_change` is **XGBoost minus reference RMSE**, averaged over paired eligible drugs. Negative values favor XGBoost. Bootstrap intervals resample paired drug differences, keeping each drug's two model errors together.

## Reproduction

From the repository root, run `python scripts/train_xgboost.py`, followed by `python scripts/plot_xgboost_results.py`, using the designated project environment. Frozen data and the drug-mean/Ridge reference tables must already be present.

Models are stored locally in `runs/xgboost/seed_<seed>/model.ubj` and excluded from Git. `runs/xgboost/model.ubj` is the selected seed-718 model. The original model is retained at `runs/xgboost/initial_1000/model.ubj`. The completed candidates are also saved in `runs/xgboost/search/`.
