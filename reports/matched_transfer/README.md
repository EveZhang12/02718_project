# Transfer on identical held-out cell-drug pairs

The question is whether cross-screen prediction error remains when cell and drug identities are held fixed. This analysis reuses the current drug-mean, Ridge, XGBoost, MLP, and GNN predictions.

## Pair selection

Pair selection has two stages:

1. **Held-out identity restriction:** join **GDSC2 test** and **CTRPv2 held-out shared cells** by cell ID and drug ID, checking the result against the supplied matched-pair table. Each pair has observed responses in both screens. GDSC2 training and validation cells are excluded; CTRPv2 labels are used only for external evaluation, after model settings and checkpoints are fixed.
2. **Reporting restriction:** retain drugs with at least **50 unique GDSC2 training cells** and **30 matched evaluation cells**. The latter count includes only cells measured for that drug in both screens.

The split holds out **cell identities**. Drugs are represented in training, so this analysis evaluates cross-screen prediction for held-out cells.

| Panel | Cells | Drugs | Pairs |
|---|---:|---:|---:|
| Complete exact overlap | 116 | 83 | 2,850 |
| Primary matched scoring panel | 116 | 41 | 2,298 |

Both screens use precisely the same cells for each drug in the primary panel. The reported **+0.3159 macro response change** and matched model-performance summaries use these **41 drugs and 2,298 pairs**. All 83 drugs remain in the pair and per-drug CSV files; `included_in_summary` identifies the 41-drug panel.

## Response agreement

Differences are **CTRPv2 minus GDSC2**, in ln(IC50 / 1 micromolar).

- Median difference over all 2,850 pairs: **0.2235**.
- Mean of per-drug mean differences over the 41 eligible drugs: **0.3159**; paired-cell 95% CI **0.1786 to 0.4499**.
- Macro within-drug cross-screen response Spearman: **0.5198**.
- Macro within-drug screen-agreement RMSE: **1.4728**; 95% CI **1.3679 to 1.5545**.

The macro summaries weight drugs equally. The pooled median uses every matched row. The Spearman values compare the two sets of observed responses, independently of any model.

![Observed response agreement](response_agreement.png)

The left panel uses all matched rows and the dashed equality line. The right panel shows within-drug correlations for the eligible 41 drugs.

## Matched model performance

| Model | GDSC2 macro RMSE | CTRPv2 macro RMSE | RMSE change |
|---|---:|---:|---:|
| Drug mean | 1.3086 | 1.7122 | 0.4036 |
| Ridge | 1.2126 | 1.5863 | 0.3737 |
| XGBoost | 1.1135 +/- 0.0110 | 1.5137 +/- 0.0069 | 0.4002 +/- 0.0042 |
| MLP | 1.1400 +/- 0.0074 | 1.5681 +/- 0.0111 | 0.4282 +/- 0.0085 |
| GNN | 1.1797 +/- 0.0209 | 1.5863 +/- 0.0191 | 0.4066 +/- 0.0280 |

XGBoost, MLP, and GNN summarize separately evaluated seeds **608, 718, 828**, using mean +/- sample SD (ddof=1). Drug-mean and Ridge have one fit; their seed and SD fields are blank. Predictions are not averaged into an ensemble.

| Model | GDSC2 macro Spearman | CTRPv2 macro Spearman | Spearman change |
|---|---:|---:|---:|
| Drug mean | Undefined | Undefined | Undefined |
| Ridge | 0.3945 | 0.4050 | 0.0105 |
| XGBoost | 0.4695 +/- 0.0147 | 0.4556 +/- 0.0065 | -0.0139 +/- 0.0108 |
| MLP | 0.4291 +/- 0.0023 | 0.3851 +/- 0.0058 | -0.0440 +/- 0.0060 |
| GNN | 0.4087 +/- 0.0082 | 0.3880 +/- 0.0105 | -0.0207 +/- 0.0067 |

Drug-mean within-drug Spearman is undefined because its predictions are constant for each drug. Response ranking and absolute error can change differently: Ridge's matched Spearman rises slightly while RMSE increases.

### Fixed-fit paired uncertainty

For stochastic models, this compact table shows **seed 718**. Full intervals for all seeds are in [summary_by_seed.csv](summary_by_seed.csv).

| Model | RMSE change | Paired-cell 95% CI |
|---|---:|---|
| Drug mean | 0.4036 | 0.2907 to 0.5138 |
| Ridge | 0.3737 | 0.2766 to 0.4646 |
| XGBoost | 0.4028 | 0.2978 to 0.4987 |
| MLP | 0.4228 | 0.3187 to 0.5173 |
| GNN | 0.4298 | 0.3272 to 0.5247 |

All **11 fixed-fit intervals** for the aggregate RMSE change lie above zero. XGBoost has the lowest average matched RMSE in both screens. The higher external errors persist on identical pairs, so cohort composition alone does not explain the external gap.

![Models on the exact common panel](model_comparison.png)

Gray error bars show seed SD, separately from the fixed-fit paired-cell intervals.

## Bootstrap and prediction details

We resample the **116 cell identities with replacement 5,000 times**, using seed **718**. Every sampled cell brings all its measured matched drug responses. The same multiplicities apply to both screens, all drugs, and all models. For each draw, recompute per-drug RMSE, average drugs equally, and subtract GDSC2 from CTRPv2. The 2.5th and 97.5th percentiles give confidence limits. Per-drug intervals and class intervals use the same draws.

This preserves dependence among measurements from one cell. The intervals describe cell-sampling uncertainty for the observed drug panel and fixed fitted models; across-seed SD describes training variation. Model-versus-model tests with multiple-testing correction remain a separate step.

The expression and drug inputs are identical across screens. Saved screen-specific predictions agree within floating-point tolerance; the maximum observed difference is **4.77e-07**. We use the GDSC-side prediction against both targets, retaining the saved CTRPv2 value for checking. This performs no response-based calibration.

## Files and columns

| File | Meaning |
|---|---|
| [matched_pairs.csv](matched_pairs.csv) | 2,850 exact pairs: cell/drug IDs, both observed responses, `response_change`, reporting flag, drug name, pathway |
| [response_per_drug.csv](response_per_drug.csv) | 83 drugs: training/matched counts, eligibility, mean/median response shift, screen-agreement RMSE, cross-screen Spearman, paired-cell CI for the mean shift, annotations |
| [response_summary.csv](response_summary.csv) | Complete/eligible panel sizes, pooled median shift, macro response shift/agreement, confidence limits, bootstrap settings |
| [predictions.csv](predictions.csv) | 31,350 rows: 2,850 pairs x 11 fits; model/seed, cell/drug IDs, common prediction, saved CTRPv2 prediction; join `matched_pairs.csv` for observed labels |
| [prediction_consistency.csv](prediction_consistency.csv) | Eleven fits' matched-pair counts and maximum difference between saved screen-specific predictions |
| [model_per_drug.csv](model_per_drug.csv) | 913 rows: 83 drugs x 11 fits; counts, eligibility, both RMSE/Spearman values, changes, and paired-cell RMSE confidence limits for eligible drugs |
| [summary_by_seed.csv](summary_by_seed.csv) | Eleven fixed fits: panel sizes, macro metrics for both screens and their changes; paired-cell RMSE intervals |
| [stability_summary.csv](stability_summary.csv) | Five methods: number of fits, common counts, means and sample SD across seeds; deterministic SD blank |
| [model_comparison.png](model_comparison.png) | Same-pair model RMSE, with blue bars, screen hatching, gray seed-SD error bars |
| [response_agreement.png](response_agreement.png) | Observed response scatter density and within-drug response correlation distribution |

`rmse_change` and `macro_rmse_change` are **CTRPv2 RMSE minus GDSC2 RMSE**; positive means higher external error. Spearman changes use the same subtraction, so negative means lower external ranking correlation. `*_ci_lower` and `*_ci_upper` are the paired-cell limits. Per-drug intervals for drugs outside the primary panel are blank.

## Reproduction

From the project root:

```powershell
& 'D:\download\anaconda\envs\compmed_project\python.exe' -B -X utf8 scripts/analyze_transfer.py
& 'D:\download\anaconda\envs\compmed_project\python.exe' -B -X utf8 scripts/plot_transfer_results.py
```

The analysis reads frozen data, cached annotations, and completed prediction reports. Verification independently checked the overlap, every fit's per-drug metrics and paired intervals, seed summaries, and class aggregates; expanded-cell bootstrap draws also reproduced the weighted calculations.
