# Comparison of completed drug-response models

The [summary table](summary.csv) combines completed reports on the same group-specific drug panels. Drug-mean is an additional reference; the four main models are Ridge, XGBoost, fingerprint MLP, and molecular GNN.

## Macro RMSE

Lower is better.

| Evaluation group | Drug mean | Ridge | XGBoost | MLP | GNN |
|---|---|---|---|---|---|
| GDSC2 test | 1.2017 | 1.1323 | 1.0557 +/- 0.0052 | 1.0694 +/- 0.0022 | 1.1077 +/- 0.0085 |
| CTRPv2 held-out shared cells | 1.8182 | 1.6682 | 1.6066 +/- 0.0055 | 1.6297 +/- 0.0072 | 1.6740 +/- 0.0184 |
| CTRPv2 naturally new cells | 1.8752 | 1.7665 | 1.6737 +/- 0.0013 | 1.7126 +/- 0.0081 | 1.7798 +/- 0.0195 |

Drug-mean and Ridge are deterministic single fits. XGBoost, MLP, and GNN report mean +/- sample SD across seeds **608, 718, and 828**. The metrics are averaged, not the predictions.

![Macro RMSE comparison](macro_rmse_comparison.png)

Bars show macro RMSE on a shared vertical scale starting at zero. Error bars show sample SD across training seeds for XGBoost, MLP, and GNN. Ridge and drug mean each use one fit.

## Macro within-drug Spearman

Higher is better. Drug-mean is omitted because its within-drug predictions are constant and its correlation is undefined.

| Evaluation group | Ridge | XGBoost | MLP | GNN |
|---|---|---|---|---|
| GDSC2 test | 0.3733 | 0.4246 +/- 0.0061 | 0.4164 +/- 0.0050 | 0.3930 +/- 0.0018 |
| CTRPv2 held-out shared cells | 0.3852 | 0.3990 +/- 0.0076 | 0.3766 +/- 0.0011 | 0.3784 +/- 0.0178 |
| CTRPv2 naturally new cells | 0.3430 | 0.3960 +/- 0.0046 | 0.3623 +/- 0.0083 | 0.3485 +/- 0.0099 |

## Observed RMSE ordering

- **GDSC2 test:** XGBoost < MLP < GNN < Ridge < Drug mean.
- **CTRPv2 held-out shared cells:** XGBoost < MLP < Ridge < GNN < Drug mean.
- **CTRPv2 naturally new cells:** XGBoost < MLP < Ridge < GNN < Drug mean.

The order uses mean macro RMSE and does not by itself establish statistical significance. Paired fixed-model drug-bootstrap comparisons are documented in [the GNN results](../gnn/README.md), [the MLP results](../mlp/README.md), and [the XGBoost results](../xgboost/README.md).

## Files and reproduction

- [summary.csv](summary.csv): 15 rows, comprising five methods across three evaluation groups. Columns identify the method, group, number of fits/seeds, drug/pair counts, and RMSE/Spearman means and sample SDs. Deterministic-fit SD fields and drug-mean Spearman fields are blank.
- [macro_rmse_comparison.png](macro_rmse_comparison.png): common-panel macro RMSE comparison with seed SD error bars.
- [compare_models.py](../../scripts/compare_models.py): reads the existing model summaries and regenerates this CSV and figure.

The three evaluation groups differ in drug/cell composition. The completed [matched-pair analysis](../matched_transfer/README.md) compares identical combinations, and the [drug-class analysis](../drug_class/README.md) summarizes pathway transfer. The completed [expression controls](../expression_controls/README.md) assess expression contribution.
