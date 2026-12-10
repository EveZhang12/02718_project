# XGBoost results

Model 1b uses the same 5,000 expression features and 2,048 fingerprint bits as Ridge. It adds regression trees sequentially, with each new tree correcting remaining prediction errors. Tree branches can condition expression effects on drug features.

## Training and selection

The model is fitted on all 35,095 GDSC2 training responses. A four-candidate search compares tree depths **3 and 5** with minimum child weights **1 and 5**. These are small project-level tuning choices, rather than an exhaustive search.

For each candidate, the complete GDSC2 validation set controls early stopping. Training allows at most 1,000 boosting rounds and stops after 50 consecutive rounds without a new minimum validation RMSE. Predictions use the candidate's best validation iteration. The candidate with the lowest overall validation RMSE is retained; exact ties favor the earlier candidate.

The selected training-only model is kept without a training-plus-validation refit. Internal-test and external response labels are read only after selection.

| Fixed setting | Value |
|---|---|
| Objective and validation metric | Squared-error regression; RMSE |
| Learning rate | 0.05 |
| Training-row subsampling per round | 0.8 |
| Feature subsampling per tree | 0.5 |
| L2 / L1 leaf-weight penalties | 1 / 0 |
| Tree construction | CPU histogram method, 128 bins |
| Random seed | 718 |
| CPU threads | 8 |
| XGBoost version | 2.1.4 |

Depths 3 and 5 compare two modest levels of branching complexity. Minimum child weight constrains the summed Hessian within a child node; for this equally weighted squared-error objective, it corresponds to a minimum number of training rows in that child. It is separate from the 50/30 cell-count rule used for reporting.

The histogram settings and feature subsampling keep this first search practical on CPU. Expression preprocessing is reused unchanged and fingerprint bits remain 0/1. The model's built-in row and feature sampling makes repeated-seed evaluation relevant.

The parameter definitions are documented in the [XGBoost 2.1.4 parameter reference](https://github.com/dmlc/xgboost/blob/v2.1.4/doc/parameter.rst).

## Current selected model

The selected settings are **max_depth = 5**, **min_child_weight = 5**, and **997 best boosting rounds**, with overall validation RMSE **1.074644**.

All four candidates fitted 1,000 rounds and reached the configured ceiling. This search establishes the best observed configuration within that budget, not an optimal number of rounds beyond it. The selected saved model contains 1,000 rounds, while prediction uses only its first 997.

## Result files

| File | Meaning |
|---|---|
| [validation_search.csv](validation_search.csv) | Settings, best round count, actual fitted round count, validation RMSE, runtime, and selection flag for each candidate |
| [validation_history.csv](validation_history.csv) | Validation RMSE at every fitted round for all four candidates |
| [predictions.csv](predictions.csv) | Observed and predicted log IC50 for all 28,080 primary evaluation pairs |
| [per_drug.csv](per_drug.csv) | Per-drug RMSE, Spearman, cell counts, and reporting eligibility |
| [summary.csv](summary.csv) | Macro metrics and drug-level bootstrap confidence intervals for RMSE |
| [comparisons.csv](comparisons.csv) | Paired RMSE changes relative to drug-mean and Ridge, with confidence intervals |

Round counts start at 1 in these files. `best_rounds` is the selected number of boosting rounds; `fitted_rounds` also includes any later rounds spent waiting for early stopping. When the fit reaches 1,000 rounds, the configured ceiling has been reached. The saved model can contain rounds beyond the best iteration; the estimator's `predict()` uses the best iteration automatically.

## Evaluation and interpretation

The shared evaluation functions apply the same 50-training-cell and 30-evaluation-cell rule as the earlier models. Each group uses an identical drug panel for all comparisons. Per-drug RMSE and defined Spearman correlations are averaged with equal drug weights.

In `comparisons.csv`, `rmse_change` is **XGBoost RMSE minus reference-model RMSE**, averaged over paired eligible drugs. Negative changes favor XGBoost. The confidence intervals use 5,000 bootstrap resamples of paired drug differences with seed 718. They describe variability across drugs for fixed models.

The selected model is saved locally at `runs/xgboost/model.ubj` and excluded from Git. The script `scripts/train_xgboost.py` regenerates the results using the frozen data. Baseline comparison tables must already exist.

These are formal results for the primary seed, 718. Three-seed stability analysis remains a separate planned step. Improvement over Ridge supports the usefulness of this nonlinear predictor under the tested configuration; expression-specific contribution still requires the planned drug-only controls.
