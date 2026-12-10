# Fingerprint MLP experiment and result files

Model 2 uses separate expression and fingerprint encoders followed by a nonlinear prediction head. The [model explanation](../../docs/mlp.md) covers the architecture, learning process, and relationship to Ridge, XGBoost, and the later GNN.

## Training protocol

All 35,095 GDSC2 training responses fit the network. All 6,183 validation responses control configuration and checkpoint selection. The search crosses learning rates **0.001 and 0.0003** with dropout probabilities **0.1 and 0.3**, for four candidates at seed **718**.

| Setting | Value |
|---|---|
| Expression encoder | 5,000 -> 256 -> 128 |
| Fingerprint encoder | 2,048 -> 256 -> 128 |
| Prediction head | 256 -> 128 -> 1 |
| Activation and output | ReLU hidden layers; unrestricted linear output |
| Optimizer and weight decay | AdamW; 0.0001 |
| Batch size | 256 response pairs |
| Maximum epochs and patience | 200; 20 epochs without a new validation RMSE minimum |
| Selection metric | Overall response-row validation RMSE |
| Final training seeds | 608, 718, 828 |
| Execution | PyTorch 2.5.1+cpu; 8 CPU threads |

The selected seed-718 fit is reused. Seeds 608 and 828 use the same selected learning rate, dropout, architecture, and stopping rule, while selecting their own best validation epochs. Best weights are restored before evaluation. Training plus validation are not combined for refitting. No test or external labels select settings.

## Current results

The selected configuration is **learning rate 0.001, dropout 0.1**, with seed-718 validation RMSE **1.080914** at **epoch 33**. That fit completed **53 epochs** before early stopping, and its best weights were restored.

### Four-candidate search (seed 718)

| Learning rate | Dropout | Best epoch | Fitted epochs | Validation RMSE | Selected |
|---:|---:|---:|---:|---:|---|
| 0.001 | 0.1 | 33 | 53 | 1.080914 | Yes |
| 0.001 | 0.3 | 52 | 72 | 1.084766 | No |
| 0.0003 | 0.1 | 38 | 58 | 1.084918 | No |
| 0.0003 | 0.3 | 42 | 62 | 1.084680 | No |

### Selected configuration across seeds

| Seed | Best epoch | Fitted epochs | Validation RMSE |
|---:|---:|---:|---:|
| 608 | 16 | 36 | 1.082136 |
| 718 | 33 | 53 | 1.080914 |
| 828 | 21 | 41 | 1.082666 |

### Test and external performance

| Evaluation group | Ridge RMSE | XGBoost RMSE (mean +/- SD) | MLP RMSE (mean +/- SD) | MLP Spearman (mean +/- SD) |
|---|---:|---:|---:|---:|
| GDSC2 test | 1.1323 | 1.0557 +/- 0.0052 | 1.0694 +/- 0.0022 | 0.4164 +/- 0.0050 |
| CTRPv2 held-out shared cells | 1.6682 | 1.6066 +/- 0.0055 | 1.6297 +/- 0.0072 | 0.3766 +/- 0.0011 |
| CTRPv2 naturally new cells | 1.7665 | 1.6737 +/- 0.0013 | 1.7126 +/- 0.0081 | 0.3623 +/- 0.0083 |

XGBoost has lower mean macro RMSE than the fingerprint MLP in all three groups. For this cohort and tuning budget, the neural fingerprint model does not improve macro RMSE over the tree ensemble.

| Reference | Paired intervals below zero | Paired comparisons |
|---|---:|---:|
| drug_mean | 9 | 9 |
| ridge | 7 | 9 |
| xgboost | 0 | 9 |

The interval counts describe paired drug-bootstrap comparisons for fixed models, separately for three seeds and three groups. Intervals below zero favor the MLP. Full signed changes and limits are in [comparisons_by_seed.csv](comparisons_by_seed.csv).

![Fingerprint MLP validation learning curves](validation_curves.png)

Thin gray dashed vertical lines mark best validation epochs. Best weights were restored before prediction.

## Files and columns

| File or folder | Meaning |
|---|---|
| [validation_search.csv](validation_search.csv) | Learning rate, dropout, seed, best/fitted epochs, validation RMSE, runtime, and final selection flag |
| [validation_history.csv](validation_history.csv) | Epoch, training MSE, validation RMSE, elapsed seconds, candidate settings, and seed |
| [selected_config.json](selected_config.json) | Selected settings, layer widths, optimizer, batch size, stopping rule, seeds, and execution details |
| [seed_details.csv](seed_details.csv) | Selected-configuration training details for each seed |
| [summary_by_seed.csv](summary_by_seed.csv) | Nine rows: three seeds times three evaluation groups |
| [stability_summary.csv](stability_summary.csv) | Mean and sample standard deviation (ddof=1) of macro RMSE and Spearman across seeds |
| [comparisons_by_seed.csv](comparisons_by_seed.csv) | Paired drug-level RMSE differences against drug-mean, Ridge, and XGBoost for each seed |
| [validation_curves.png](validation_curves.png) | Four-candidate and selected three-seed validation curves; gray dashed vertical lines mark best epochs |
| [seed_608/](seed_608/), [seed_718/](seed_718/), [seed_828/](seed_828/) | Each seed's training history, predictions, per-drug metrics, summary, and reference comparisons |
| [predictions.csv](predictions.csv) | Primary seed-718 observed and predicted responses for all 28,080 evaluation pairs |
| [per_drug.csv](per_drug.csv) | Primary seed-718 per-drug RMSE, Spearman, counts, and scoring eligibility |
| [summary.csv](summary.csv) | Primary seed-718 macro metrics and drug-bootstrap RMSE confidence intervals |
| [comparisons.csv](comparisons.csv) | Primary seed-718 paired reference comparisons |

The four primary CSV files are identical to their counterparts in `seed_718/`. Each seed folder contains:

- `training_history.csv`: `epoch`, `training_mse`, `validation_rmse`, `seconds`. Training MSE averages the minibatch losses during that epoch with dropout active; validation RMSE is evaluated at the epoch's end with dropout disabled.
- `predictions.csv`: `dataset`, `pair_id`, `cell_id`, `drug_id`, `response`, `prediction`.
- `per_drug.csv`: evaluation group, drug ID, training/evaluation cell counts, response-pair count, `rmse`, `spearman`, and `included_in_summary`.
- `summary.csv`: evaluation group, drug/pair counts, macro RMSE, its bootstrap limits, and macro Spearman.
- `comparisons.csv`: seed, evaluation group, reference, drug count, reference macro RMSE, paired RMSE change, and bootstrap limits.

An epoch is one training-data pass. `best_epoch` identifies the saved validation checkpoint; `fitted_epochs` also includes any later epochs spent waiting for early stopping. Checkpoints store the best weights, not the final epoch's weights.

## Metrics and comparisons

The same reporting rule as the other models requires 50 training cells and 30 evaluation cells per drug. All 246 drugs remain in training. The scored panels contain 134 drugs internally, 65 in CTRPv2 held-out shared cells, and 71 in naturally new cells. Macro metrics weight drugs equally.

The main results average each seed's metrics and report sample standard deviation. Predictions are not averaged into an ensemble. Per-seed 95% RMSE confidence intervals use 5,000 bootstrap resamples of eligible drugs with bootstrap seed 718.

`rmse_change` is **MLP minus reference RMSE**, averaged over paired eligible drugs. Negative values favor the MLP. Confidence intervals resample paired drug differences. Drug-mean and Ridge are fixed references; each MLP seed is compared against the XGBoost model with the corresponding seed.

The full MLP uses both expression and fingerprints. The completed [drug-only and shuffled-expression controls](../expression_controls/README.md) compare retrained models to assess expression contribution.

## Reproduction

Use the designated project environment to run `python scripts/train_mlp.py`, followed by `python scripts/plot_mlp_results.py` from the project root with the designated interpreter. Frozen data and completed baseline/XGBoost reports provide the common inputs and comparison panels.

Best checkpoints are saved locally at `runs/mlp/seed_<seed>/model.pt` and excluded from Git. Each contains `state_dict`, learning rate, dropout, seed, best/fitted epochs, validation RMSE, and runtime. Completed search-candidate checkpoints are retained in `runs/mlp/search/`.
