# Model 2: GDSC2 results

Model 2 combines 5,000 standardized gene-expression features with a 2,048-bit molecular fingerprint. It predicts `ln(IC50 / 1 µM)`, a continuous drug-sensitivity response; lower values indicate greater sensitivity.

The formal run used all 35,095 training records (427 cell lines and 246 drugs). It completed **28 epochs** and retained **epoch 13**, selected by the lowest pooled validation RMSE. Training, validation, and test cell lines are disjoint. Test labels were evaluated after model selection.

| Test aggregation | Model 2 RMSE | Drug-mean RMSE | Model 2 Spearman | Drug-mean Spearman |
|---|---:|---:|---:|---:|
| Pooled: 10,168 records, 244 drugs | 1.0944 | 1.2238 | 0.8516 | 0.8123 |
| Per-drug macro average: 8,688 records, 134 drugs | 1.0827 | 1.2017 | 0.4066 | Undefined |

**RMSE** measures numerical prediction error; lower is better. **Spearman rank correlation** measures ordering agreement; higher is better and it is not accuracy. Pooled metrics combine all records. Macro metrics give each drug equal weight after computing its metric separately.

The fixed panel requires at least 50 training cells and 30 test cells per drug. It is selected by coverage, not performance. The drug-mean baseline predicts each drug's training mean for every cell. Its predictions are constant within each drug, so per-drug Spearman is undefined and remains blank in the CSV.

Model 2 has lower RMSE for 114 of 134 panel drugs. The model-minus-baseline macro RMSE difference is -0.1190, with a paired cell-line bootstrap 95% interval of [-0.1563, -0.0840]. The bootstrap uses 1,000 resamples and seed 1718. It describes fixed-model sampling uncertainty, not variation across retraining seeds.

| File | Purpose |
|---|---|
| `figure1_training_curves.png` / `.svg` | Training/validation curves and selected epoch; training minibatch MSE includes dropout, while validation disables dropout |
| `figure2_per_drug_test_results.png` / `.svg` | Per-drug RMSE comparison and model Spearman distribution |
| `figure3_key_metrics.png` / `.svg` | Pooled training/validation/test metrics and test macro RMSE with 95% intervals |
| `metrics_summary.csv` | Exact pooled and macro metrics, with record/cell/drug counts |
| `per_drug_results_with_confidence_intervals.csv` | Drug IDs, per-drug metrics, and paired bootstrap intervals |
| `training_history.csv` | All 28 epochs of training and validation metrics |
| `experiment_summary.json` | Architecture, training settings, exact bootstrap summary, and verified provenance |

The English filenames, table headers, and categorical labels replace their original Chinese presentation. Numerical cells, drug IDs, row order, and undefined-value blanks are preserved. The confidence-interval figure uses the matching archived evaluation verified against all three original CSV files. See `experiment_summary.json` for source hashes.

These are results from the original Model 2 experiment, not a new training run. They do not establish clinical performance, cross-screen transfer, or an independent expression contribution. Raw data, trained weights, and complete run artifacts are not included in this result folder.

![Training curves](figure1_training_curves.png)
![Per-drug results](figure2_per_drug_test_results.png)
![Key metrics](figure3_key_metrics.png)
