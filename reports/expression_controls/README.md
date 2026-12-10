# Expression contribution: retrained MLP controls

The controls ask whether the fingerprint MLP benefits from cell-specific expression beyond drug structure and a drug's average training response. The completed [full MLP](../mlp/README.md) is reused as the reference.

## Designs

**Drug-only MLP:** fingerprint encoder 2,048 -> 256 -> 128, followed by a 128 -> 128 -> 1 prediction head. Hidden layers use ReLU and the searched dropout; the output is linear. There is no expression encoder. Training uses every response row; evaluation predicts once per drug before mapping predictions to rows. All cells receive exactly the same prediction for a drug, so within-drug Spearman is undefined.

Drug-mean directly uses each drug's training response mean. Drug-only learns from fingerprints using weights shared across drugs, so it need not reproduce those means exactly.

**Shuffled-expression MLP:** the exact `FingerprintMLP` class, including both encoders and the prediction head. Whole 5,000-value profiles are randomly reassigned one-to-one between cells within each cohort, without self-matches. Targets and drug features stay attached to their original cell-drug rows.

Mappings use the label-free cell registry for **427 training, 76 validation, 126 test, and 256 naturally new cells**, permuted as four separate cohorts. A shared CTRPv2 cell reuses its GDSC2 test-cell mapping. The assigned profile stays fixed for every drug, epoch, and tuning candidate within a seed. Previously fitted preprocessing is unchanged. Three seeds produce three saved mappings.

## Training protocol

Both controls independently search learning rates **0.001, 0.0003** and dropout probabilities **0.1, 0.3** at seed **718**, selecting by overall validation RMSE. This matches the full MLP's four-candidate budget.

- All **35,095 training responses** fit the models; all **6,183 validation responses** control configuration and checkpoint selection.
- AdamW, weight decay **0.0001**, batch size **256**, maximum **200 epochs**, patience **20 epochs**.
- Reuse the selected seed-718 fit; train **608 and 828** using those settings and each seed's best validation epoch.
- Restore best weights; no train-plus-validation refit. Each control's evaluation labels are read after its settings and checkpoints are fixed.
- PyTorch **2.5.1+cpu**, eight CPU threads; no new dependencies.

### Drug-only MLP

Selected learning rate **0.001**, dropout **0.1**; **574,081** trainable parameters.

| Learning rate | Dropout | Best epoch | Fitted epochs | Validation RMSE | Selected |
|---:|---:|---:|---:|---:|---|
| 0.001 | 0.1 | 53 | 73 | 1.184577 | Yes |
| 0.001 | 0.3 | 23 | 43 | 1.186572 | No |
| 0.0003 | 0.1 | 32 | 52 | 1.184635 | No |
| 0.0003 | 0.3 | 8 | 28 | 1.186698 | No |

### Shuffled-expression MLP

Selected learning rate **0.0003**, dropout **0.3**; **1,903,617** trainable parameters.

| Learning rate | Dropout | Best epoch | Fitted epochs | Validation RMSE | Selected |
|---:|---:|---:|---:|---:|---|
| 0.001 | 0.1 | 9 | 29 | 1.213072 | No |
| 0.001 | 0.3 | 8 | 28 | 1.212593 | No |
| 0.0003 | 0.1 | 10 | 30 | 1.212573 | No |
| 0.0003 | 0.3 | 10 | 30 | 1.200627 | Yes |

### Drug-only MLP: selected settings across seeds

| Seed | Best epoch | Fitted epochs | Validation RMSE |
|---:|---:|---:|---:|
| 608 | 41 | 61 | 1.185162 |
| 718 | 53 | 73 | 1.184577 |
| 828 | 47 | 67 | 1.183239 |

### Shuffled-expression MLP: selected settings across seeds

| Seed | Best epoch | Fitted epochs | Validation RMSE |
|---:|---:|---:|---:|
| 608 | 14 | 34 | 1.211690 |
| 718 | 10 | 30 | 1.200627 |
| 828 | 10 | 30 | 1.233066 |

## Results

The reporting panels contain **134 / 65 / 71 drugs** and **8,688 / 4,985 / 10,889 responses**, as in the full MLP. All 246 drugs remain in training. Reporting requires at least 50 training cells and 30 evaluation cells per drug.

### Macro RMSE

| Evaluation group | Drug mean | Drug-only | Shuffled expression | Full MLP |
|---|---:|---:|---:|---:|
| GDSC2 test | 1.2017 | 1.2031 +/- 0.0014 | 1.2317 +/- 0.0056 | 1.0694 +/- 0.0022 |
| CTRPv2 held-out shared cells | 1.8182 | 1.8108 +/- 0.0008 | 1.7948 +/- 0.0166 | 1.6297 +/- 0.0072 |
| CTRPv2 naturally new cells | 1.8752 | 1.8700 +/- 0.0020 | 1.8758 +/- 0.0434 | 1.7126 +/- 0.0081 |

Neural values are mean +/- sample SD (ddof=1) across **608, 718, 828**, without prediction averaging. Shuffled-expression SD includes training and permutation variation.

### Within-drug macro Spearman

| Evaluation group | Full MLP | Shuffled expression |
|---|---:|---:|
| GDSC2 test | 0.4164 +/- 0.0050 | 0.0588 +/- 0.0151 |
| CTRPv2 held-out shared cells | 0.3766 +/- 0.0011 | 0.0464 +/- 0.0435 |
| CTRPv2 naturally new cells | 0.3623 +/- 0.0083 | 0.0001 +/- 0.0424 |

Drug-only and drug-mean Spearman values are undefined because predictions are constant within each drug. CSV entries are blank, not zero.

The full MLP has lower macro RMSE than both controls in every seed/group comparison. All **18 paired drug-bootstrap 95% intervals** for control-minus-full-MLP RMSE lie above zero (two controls x three seeds x three groups). Correctly matched expression therefore adds predictive information beyond the drug-only network for this fingerprint MLP, including both external groups.

![Expression-control macro RMSE](macro_rmse_comparison.png)

Blue bars show RMSE; gray error bars show seed SD for neural models.

### Paired RMSE comparisons

Each control seed is compared with the matching-seed full MLP and the fixed drug-mean baseline. `rmse_change` is **control minus reference RMSE**, averaged over the same eligible drugs. Positive changes against `full_mlp` favor the full MLP; negative changes favor the control.

| Comparison | 95% CI above zero | CI includes zero | CI below zero |
|---|---:|---:|---:|
| Drug-only minus full MLP | 9 | 0 | 0 |
| Shuffled minus full MLP | 9 | 0 | 0 |

Each row summarizes three seeds x three groups. Intervals use **5,000 paired drug-bootstrap resamples** with bootstrap seed **718**, describing variation across drugs for a fixed model pair, separately from seed SD. Per-seed summaries also provide macro-RMSE drug-bootstrap intervals.

![Control validation curves](validation_curves.png)

Thin gray dashed lines mark best validation epochs.

## Files and columns

| File or folder | Purpose |
|---|---|
| [summary.csv](summary.csv) | Twelve rows: four methods x three groups; model, group, seed count, drug/pair counts, metric means and seed SD |
| [comparisons_by_seed.csv](comparisons_by_seed.csv) | Thirty-six rows: two controls x three seeds x three groups x two references; includes control and signed paired RMSE changes |
| [macro_rmse_comparison.png](macro_rmse_comparison.png) | RMSE comparison with seed-SD error bars |
| [validation_curves.png](validation_curves.png) | Four-candidate and three-seed validation curves for each control |
| [drug_only/](drug_only/), [shuffled_expression/](shuffled_expression/) | Independently tuned experiments with the common file structure below |

Each control folder contains:

| File | Purpose and columns |
|---|---|
| `validation_search.csv` | Four candidates: control, seed, learning rate, dropout, best/fitted epochs, validation RMSE, runtime seconds, selection flag |
| `validation_history.csv` | Candidate settings and seed with epoch, training MSE, validation RMSE, elapsed seconds |
| `selected_config.json` | Architecture, parameter count, selected settings, optimizer/stopping rules, seeds, execution details, shuffle definition |
| `seed_details.csv` | Selected-configuration training details for seeds 608, 718, 828 |
| `summary_by_seed.csv` | Nine rows: three seeds x three groups; macro metrics and drug-bootstrap RMSE limits |
| `stability_summary.csv` | Three groups with metric means and sample SD across seeds |
| `comparisons_by_seed.csv` | Eighteen paired control-minus-reference comparisons across seeds |
| `predictions.csv`, `per_drug.csv`, `summary.csv`, `comparisons.csv` | Primary seed-718 copies of the corresponding seed-folder files |
| `seed_608/`, `seed_718/`, `seed_828/` | Training histories, predictions, metrics, and comparisons for each seed |

Each seed folder contains:

- `training_history.csv`: `epoch`, sample-weighted minibatch `training_mse` with dropout active, end-of-epoch `validation_rmse` with dropout disabled, elapsed `seconds`.
- `predictions.csv`: `dataset`, `pair_id`, `cell_id`, `drug_id`, `response`, `prediction`; all **28,080** evaluation pairs before reporting filters.
- `per_drug.csv`: group, drug ID, training/evaluation cell counts, response count, RMSE, Spearman, `included_in_summary`; **418** drug/group rows.
- `summary.csv`: group, eligible drug/pair counts, macro RMSE and 95% drug-bootstrap limits, macro Spearman.
- `comparisons.csv`: seed, group, reference, paired drug count, reference macro RMSE, `rmse_change`, confidence limits.
- `expression_mapping.csv` (**shuffled only**): **885** assignments with `seed`, `cohort`, `cell_index`, `cell_id`, `donor_cell_index`, `donor_cell_id`. Shared-screen cells follow the test-cell mapping.

`best_epoch` identifies the restored checkpoint; `fitted_epochs` includes waiting for early stopping. Checkpoints hold best weights and training metadata, saved locally in `runs/expression_controls/<control>/search/` and `seed_<seed>/model.pt`. These and console logs under `runs/expression_controls/` are excluded from Git.

## Reproduction and checks

From the project root, use the designated interpreter:

```powershell
& 'D:\download\anaconda\envs\compmed_project\python.exe' -B -X utf8 scripts/train_expression_controls.py
& 'D:\download\anaconda\envs\compmed_project\python.exe' -B -X utf8 scripts/plot_expression_controls.py
```

`--control drug_only` or `--control shuffled_expression` runs one control. Full-MLP and drug-mean reports supply references; the commands do not retrain them.

Separate smoke checks verified dimensions, finite gradients, constant drug-only predictions, reproducible within-cohort permutations, and shared-cell mapping reuse. Formal checks reloaded all fourteen search/final checkpoints, reproduced best-validation RMSE and all six sets of evaluation predictions, and independently checked panels, metrics, bootstrap intervals, and seed summaries. Earlier model results and frozen data were preserved.
