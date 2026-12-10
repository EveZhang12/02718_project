# Ridge regression results

Model 1a predicts log IC50 from the concatenation of 5,000 preprocessed expression features and 2,048 binary Morgan fingerprint bits. It fits a linear model with an unpenalized intercept and an L2 penalty on the coefficients.

## Fitting and model selection

- Fit on all 35,095 GDSC2 training responses.
- Compare alpha values **1, 10, 100, 1,000, and 10,000**, selecting the lowest overall RMSE across the complete GDSC2 validation table.
- Keep the selected training-only model without a train-plus-validation refit.
- Use scikit-learn 1.5.2 Ridge with the LSQR solver, tolerance `1e-8`, maximum 3,000 iterations, and four CPU threads. Solver iterations are numerical optimization steps, not neural-network epochs.
- Reuse the supplied expression preprocessing and leave fingerprints as binary inputs. The intercept is fitted using training data only.

The loss is the sum of squared training errors plus `alpha * sum(coefficient ** 2)`. Larger alpha imposes stronger coefficient shrinkage. See the [Ridge documentation](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.Ridge.html).

## Result files

| File | Meaning |
|---|---|
| [validation_search.csv](validation_search.csv) | Validation RMSE, solver iterations, elapsed seconds, and selection flag for each candidate alpha |
| [predictions.csv](predictions.csv) | Observed and predicted log IC50 for all 28,080 response pairs in the three evaluation groups |
| [per_drug.csv](per_drug.csv) | Per-drug RMSE, Spearman correlation, cell counts, and 50/30 reporting eligibility |
| [summary.csv](summary.csv) | Macro metrics, RMSE confidence intervals, and paired RMSE changes relative to the drug-mean baseline |

Evaluation uses the same count-based drug panels as the drug-mean baseline. RMSE and Spearman are averaged separately across eligible drugs; undefined correlations are omitted from the correlation average. RMSE confidence intervals use 5,000 drug-level bootstrap resamples with seed 718.

In `summary.csv`, `rmse_change_vs_drug_mean` is Ridge RMSE minus drug-mean RMSE, averaged over paired drugs. Negative values favor Ridge. Its confidence interval resamples the paired per-drug differences, so both models use the same drugs in each resample. These intervals describe variability across drugs for fixed fitted models.

The fitted coefficients, intercept, and selected alpha are saved locally in `runs/ridge/model.npz`, which is excluded from Git. The model and predictions can be regenerated with `scripts/train_ridge.py` using the same data and dependencies.

This additive linear model has no explicit expression-by-drug interactions. Its expression effects are shared across drugs; beating the drug-mean baseline alone does not establish the expression contribution beyond drug structure.
