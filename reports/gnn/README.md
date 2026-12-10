# Molecular GNN experiment and result files

Model 3 combines a bond-aware molecular graph encoder with the exact expression-encoder and prediction-head classes used by the fingerprint MLP. Each model learns its own weights. See [the model explanation](../../docs/gnn.md) for graph features, message equations, batching, and modeling choices.

## Training protocol

All **35,095 GDSC2 training responses** fit the models. All **6,183 validation responses** control configuration and checkpoint selection. The four-candidate search crosses learning rates **0.001 and 0.0003** with dropout probabilities **0.1 and 0.3**, using selection seed **718**.

| Setting | Value |
|---|---|
| Expression encoder | 5,000 -> 256 -> 128; same class as MLP |
| Graph encoder | Atom projection 53 -> 64; two bond-aware message layers; mean pooling; 64 -> 128 |
| Prediction head | 256 -> 128 -> 1; same class as MLP |
| Trainable parameters | 1,384,577 |
| Optimizer and loss | AdamW; weight decay 0.0001; MSE |
| Batch size | 256 response pairs |
| Maximum epochs and patience | 200 and 20 |
| Selection metric | Overall response-row validation RMSE |
| Training seeds | 608, 718, 828 |
| Execution | PyTorch 2.5.1+cpu; eight CPU threads |

Graph width and depth are fixed, rather than extra searched parameters. The tuning grid and stopping rules match the MLP. The selected seed-718 fit is reused. Seeds 608 and 828 use the same selected settings and their own best validation checkpoints. No train-plus-validation refit is performed. Test and CTRPv2 labels are read only after settings and checkpoints are fixed.

During training, each minibatch recomputes the disconnected drug graphs with current weights and dropout. A drug's repeated response rows in that minibatch share its graph embedding. Evaluation disables dropout and encodes each drug once per evaluation call.

## Selected configuration

The selected configuration is **learning rate 0.001, dropout 0.3**. Seed **718** reached validation RMSE **1.112667** at **epoch 143**, completed **163 epochs**, and restored its best weights before evaluation.

All four search candidates stopped early before the 200-epoch limit.

### Four-candidate search (seed 718)

| Learning rate | Dropout | Best epoch | Fitted epochs | Validation RMSE | Selected |
|---|---|---|---|---|---|
| 0.001 | 0.1 | 72 | 92 | 1.119133 | No |
| 0.001 | 0.3 | 143 | 163 | 1.112667 | Yes |
| 0.0003 | 0.1 | 131 | 151 | 1.135628 | No |
| 0.0003 | 0.3 | 141 | 161 | 1.154578 | No |

### Selected configuration across seeds

| Seed | Best epoch | Fitted epochs | Validation RMSE |
|---|---|---|---|
| 608 | 81 | 101 | 1.124716 |
| 718 | 143 | 163 | 1.112667 |
| 828 | 105 | 125 | 1.108935 |

## Test and external results

| Evaluation group | Drugs | Response pairs | GNN macro RMSE (mean +/- SD) | GNN macro Spearman (mean +/- SD) |
|---|---|---|---|---|
| GDSC2 test | 134 | 8,688 | 1.1077 +/- 0.0085 | 0.3930 +/- 0.0018 |
| CTRPv2 held-out shared cells | 65 | 4,985 | 1.6740 +/- 0.0184 | 0.3784 +/- 0.0178 |
| CTRPv2 naturally new cells | 71 | 10,889 | 1.7798 +/- 0.0195 | 0.3485 +/- 0.0099 |

Mean and sample standard deviation (ddof=1) are calculated from separately evaluated seed metrics. Predictions are not averaged into an ensemble. Per-seed drug-bootstrap confidence intervals use 5,000 eligible-drug resamples with bootstrap seed 718.

With this cohort and tuning budget, the fingerprint MLP has lower mean macro RMSE than the GNN in all three groups. Seven of nine paired seed/group drug-bootstrap intervals favor MLP; the other two include zero.

### Paired reference comparisons

| Reference | Intervals below zero | Intervals including zero | Intervals above zero |
|---|---|---|---|
| Drug mean | 9 | 0 | 0 |
| Ridge | 3 | 4 | 2 |
| XGBoost | 0 | 0 | 9 |
| MLP | 0 | 2 | 7 |

Each reference has nine comparisons: three seeds times three evaluation groups. Differences are **GNN minus reference per-drug RMSE**, averaged over paired eligible drugs. Negative changes favor GNN. An interval entirely above zero favors the reference. Intervals including zero do not establish a clear direction in that comparison.

Drug-mean and Ridge are fixed references. XGBoost and MLP references use the corresponding training seed. These fixed-model drug-bootstrap intervals are separate from seed SD and do not replace the later planned cell-line bootstrap or multiple-testing-adjusted analyses.

![Molecular GNN validation curves](validation_curves.png)

Thin gray dashed vertical lines mark best validation epochs. Best weights are restored before prediction.

## Files and columns

| File or folder | Purpose |
|---|---|
| [validation_search.csv](validation_search.csv) | Four candidates' settings, best/fitted epochs, validation RMSE, runtime, and selection flag |
| [validation_history.csv](validation_history.csv) | Training MSE and validation RMSE at every epoch, plus candidate settings and elapsed time |
| [selected_config.json](selected_config.json) | Selected learning rate/dropout, architecture, optimizer, stopping rule, seeds, and environment |
| [seed_details.csv](seed_details.csv) | Best/fitted epochs, validation RMSE, and runtime for each final seed |
| [summary_by_seed.csv](summary_by_seed.csv) | Each seed's macro metrics and drug-bootstrap RMSE confidence intervals |
| [stability_summary.csv](stability_summary.csv) | Three-seed metric means and sample standard deviations |
| [comparisons_by_seed.csv](comparisons_by_seed.csv) | Paired RMSE changes and bootstrap intervals against all four references, for every seed/group |
| [validation_curves.png](validation_curves.png) | Search and three-seed validation curves with gray dashed best-epoch guides |
| [seed_608/](seed_608/), [seed_718/](seed_718/), [seed_828/](seed_828/) | Each seed's history, predictions, per-drug metrics, summary, and comparisons |
| [predictions.csv](predictions.csv), [per_drug.csv](per_drug.csv), [summary.csv](summary.csv), [comparisons.csv](comparisons.csv) | Primary seed-718 outputs; identical to corresponding seed-folder files |

Each seed folder contains:

- `training_history.csv`: `epoch`, `training_mse`, `validation_rmse`, `seconds`. Training MSE averages minibatch losses with dropout active; validation RMSE is evaluated at the epoch's end with dropout off.
- `predictions.csv`: `dataset`, `pair_id`, `cell_id`, `drug_id`, `response`, `prediction`. All 28,080 primary evaluation pairs are retained.
- `per_drug.csv`: drug identity, training/evaluation cell counts, response-pair count, RMSE, Spearman, and reporting eligibility.
- `summary.csv`: eligible drug/pair counts, macro RMSE and bootstrap limits, and macro Spearman.
- `comparisons.csv`: reference, seed, dataset, paired drug count, reference macro RMSE, signed RMSE change, and bootstrap limits.

All 246 drugs remain in training. The shared 50-training-cell / 30-evaluation-cell reporting rule produces scoring panels of 134, 65, and 71 drugs and 8,688, 4,985, and 10,889 response pairs. Macro metrics weight drugs equally.

## Reproduction

Use the designated interpreter from the project root:

```powershell
& "D:\download\anaconda\envs\compmed_project\python.exe" -B -X utf8 scripts/train_gnn.py
& "D:\download\anaconda\envs\compmed_project\python.exe" -B -X utf8 scripts/plot_gnn_results.py
& "D:\download\anaconda\envs\compmed_project\python.exe" -B -X utf8 scripts/compare_models.py
```

Best checkpoints are stored locally in `runs/gnn/seed_<seed>/model.pt`, with state dictionaries and training metadata. Candidate checkpoints are in `runs/gnn/search/` and the formal training log is `runs/gnn/training.log`. These local run artifacts are excluded from Git.

The prior smoke checks remain separate: they verified graph operations and gradients without saving performance outputs.
