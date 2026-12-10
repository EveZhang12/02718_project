# Understanding Ridge regression in this project

Model 1a is a linear regression model with an L2 penalty. It uses gene expression and drug structure to predict log IC50. This guide explains the fitted model, its limitations, and how the explanation maps to the current code.

## Prediction from expression and fingerprints

Each response row identifies one cell and one drug. The model input is:

- 5,000 preprocessed gene-expression values for the cell.
- 2,048 binary Morgan fingerprint bits for the drug.

[scripts/data_utils.py](../scripts/data_utils.py), through `make_fingerprint_inputs()`, concatenates expression first and fingerprints second. Each row therefore has 7,048 features. Ridge learns 7,048 coefficients and one intercept:

```text
predicted log IC50 = intercept
                  + sum(expression values * expression coefficients)
                  + sum(fingerprint bits * fingerprint coefficients)
```

A lower predicted log IC50 indicates greater predicted sensitivity. The intercept and coefficients are learned jointly from all training responses. Drug and cell IDs locate the features; they are not additional model inputs.

## What shared expression coefficients mean

There is one fitted expression coefficient per gene. That coefficient is used for every drug.

For illustration, suppose there is only one expression feature and its fitted coefficient is -1:

```text
Drug A: predicted log IC50 = 4 - expression
Drug B: predicted log IC50 = 7 - expression
```

The constants 4 and 7 stand for the intercept plus each drug's fingerprint contribution in this example. They are illustrative values, not training-drug means.

| Cell | Expression value | Drug A prediction | Drug B prediction |
|---|---:|---:|---:|
| Cell 1 | 1 | 3 | 6 |
| Cell 2 | 3 | 1 | 4 |

Increasing expression by 2 lowers the prediction by 2 for both drugs. This model cannot assign that gene a coefficient of -1 for Drug A and +1 for Drug B.

The same property holds with all 5,000 expression features. For two fixed cells, their predicted difference is:

```text
prediction(cell 1, drug) - prediction(cell 2, drug)
    = sum((expression of cell 1 - expression of cell 2)
          * expression coefficients)
```

The drug contribution cancels. Therefore, **the same set of cells receives the same predicted ranking under every drug**, although the predicted levels differ. Per-drug Spearman values can still differ because observed responses and measured cell subsets differ.

This limitation follows from the additive model and our concatenated inputs. Ridge could use explicitly constructed interaction features, but the current implementation does not include them. The planned nonlinear models can represent expression effects that depend on drug structure; their predictive benefit must be evaluated.

## Why use an L2 penalty

The training objective is:

```text
sum of squared training prediction errors
    + alpha * sum of squared coefficients
```

The intercept is not penalized. The penalty discourages large coefficients, which can help stabilize estimates when expression genes and fingerprint bits are correlated. Ridge generally shrinks coefficients rather than selecting a smaller set of genes.

Larger `alpha` means stronger shrinkage. Excessive shrinkage can underfit; weaker shrinkage allows the model to follow training data more closely. The effect of a particular alpha also depends on feature scales and the number of training observations.

## How the current code fits and selects the model

[scripts/train_ridge.py](../scripts/train_ridge.py) uses all **35,095 training responses**, covering **427 cells and 246 drugs**. It reuses the supplied expression preprocessing and leaves fingerprints as 0/1 inputs. Input matrices and training targets are converted to float64 for fitting.

The estimator is constructed as:

```python
model = Ridge(alpha=alpha, solver="lsqr", tol=1e-8, max_iter=3000)
model.fit(X_train, y_train)
```

The default fitted intercept is enabled. LSQR is an iterative numerical solver; its iterations are not neural-network epochs. The script limits numerical-library CPU threads to four. See the [scikit-learn Ridge definition](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.Ridge.html).

The five alpha candidates were retained from the original project setup. Their tenfold spacing explores several regularization strengths with a small search budget. They are project choices, not universally optimal values.

For each candidate, the script calculates **overall RMSE across all 6,183 validation responses**. This selection metric averages squared errors across response rows; it differs from the equally weighted per-drug metric used in the final reporting tables.

| Alpha | Overall validation RMSE | Selected |
|---|---:|---|
| 1 | 1.127125 | Yes |
| 10 | 1.127348 | No |
| 100 | 1.132027 | No |
| 1000 | 1.209128 | No |
| 10000 | 1.643897 | No |

Alpha 1 has the lowest validation RMSE among these candidates. Its result is very close to alpha 10, and the search does not establish a globally optimal alpha. An exact tie would favor the larger alpha under the current code.

The script keeps the selected training-only model without a training-plus-validation refit. Internal-test and CTRPv2 response labels are read after selection and are used for evaluation.

## What RMSE and Ridge Spearman measure

**RMSE** measures numerical prediction error on the log IC50 scale. The reported **macro RMSE** is the equally weighted mean of individual drugs' RMSE values.

**Within-drug Spearman correlation** compares the rankings of predicted and observed responses across cells for one drug. It ranges from -1 to 1: 1 indicates matching ranks, -1 indicates reversed ranks, and values near zero indicate little monotonic association.

For example:

| Cell | Observed log IC50 | Predicted log IC50 |
|---|---:|---:|
| A | 0 | 3 |
| B | 1 | 4 |
| C | 2 | 5 |

The ranks match perfectly, so Spearman is 1, but the predictions are all too high by 3 and RMSE is 3. Good ranking does not guarantee accurate numerical values.

[scripts/evaluation.py](../scripts/evaluation.py) calculates Spearman separately for each drug, then averages the defined correlations over the eligible drugs. The internal-test **Ridge Spearman of 0.373** is this average across 134 drugs. It is not 37.3% prediction accuracy or a correlation pooled across all drugs.

A constant observed or predicted vector has undefined Spearman correlation, which is stored as a blank CSV field and omitted from the correlation average. This is why the drug-mean baseline has no within-drug Spearman score.

## Reporting panels and uncertainty

Training includes all 246 training drugs. Reporting requires at least **50 training cells and 30 cells in the current evaluation group per drug**. The resulting panels contain 134 internal-test drugs, 65 held-out shared external drugs, and 71 naturally new external drugs. The Ridge and drug-mean comparisons use identical drug panels within each group.

RMSE confidence intervals resample eligible drugs with replacement 5,000 times using seed 718. Each resample contains the same number of drugs as the original panel. The 2.5th and 97.5th percentiles of the resampled macro RMSE values form the 95% interval. These are resamples of drugs, not repeated model fits.

The paired baseline comparison first calculates `Ridge RMSE - drug-mean RMSE` for each eligible drug and bootstraps the mean of those paired differences. Negative values favor Ridge. Both interval types describe variability across drugs for the fixed fitted models.

Current results show lower average error than the drug-mean baseline in all three groups. The completed [MLP drug-only and shuffled-expression controls](../reports/expression_controls/README.md) assess expression contribution for the fingerprint MLP.

## Where to find the implementation and outputs

| File or function | Role |
|---|---|
| [data_utils.py](../scripts/data_utils.py): `make_fingerprint_inputs()` | Retrieve features by cell and drug index, then concatenate expression and fingerprints |
| [train_ridge.py](../scripts/train_ridge.py): `main()` | Fit candidates, select by validation RMSE, save the model, and generate evaluation predictions |
| [evaluation.py](../scripts/evaluation.py): `per_drug_metrics()` | Calculate each drug's RMSE, Spearman, counts, and reporting eligibility |
| [evaluation.py](../scripts/evaluation.py): `summarize_per_drug()` | Average eligible drugs and bootstrap macro RMSE |
| [validation_search.csv](../reports/ridge/validation_search.csv) | Recorded scores and solver iterations for all five alpha candidates |
| [summary.csv](../reports/ridge/summary.csv) | Formal macro results and paired RMSE changes relative to the baseline |
| [Ridge output guide](../reports/ridge/README.md) | Descriptions of all Ridge result files and the saved local model |
