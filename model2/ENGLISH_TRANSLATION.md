# English translation and validation

The 20 original project files were reviewed. Code comments, docstrings, runtime messages, configuration descriptions, output schemas, result-table headers, categorical labels, and figure annotations are now in English. The three result CSVs and three result PNGs use English filenames, with matching references. The architecture PNG keeps its existing English filename. Four SVG versions and short English documentation were added.

## What stayed the same

- The network architecture, trainable parameters, training settings, original experimental results, record order, drug identities, and undefined-value blanks.
- All 1,894 non-Chinese CSV cells, checked as exact strings, including numerical values and drug IDs.
- The original experiment: 28 completed epochs, epoch 13 selected using validation RMSE, and a fixed 134-drug reporting panel.
- Git history, branch, remote configuration, and shared scientific data. No commit or push was performed.

The test imports were adjusted to the actual nested package location, `model2.model`. Configuration keys and future log/evaluation output fields were translated together with their readers. New English-format runs and exports use matching schemas. Historical Chinese-format run directories are not automatically rewritten.

## Verification

- Python source files parse, and JSON files load.
- No Chinese characters remain in project filenames or decoded source, documentation, configuration, CSV, or SVG text. PNGs were redrawn from English plot labels and visually inspected.
- Model initialization weights and forward predictions match the original code bit for bit under the same random seed; the network still has 1,903,617 trainable parameters.
- All eight existing tests pass. These include bounded smoke fits, checkpoint loading, deterministic training, early stopping, identity/feature alignment, and paired rank statistics.
- The saved-results export command succeeds and produces four English PNGs and four SVGs.
- The translated evaluation and full-run export interfaces were checked using the existing archived trained checkpoint, without retraining it. All eight point-metric rows match the archived evaluation within 1e-7.

The temporary evaluation integration check used 25 bootstrap replicates solely to exercise the interface. Those temporary outputs are not included here. Published results and figure intervals retain the original **1,000-replicate** evaluation with seed 1718.

## Data and provenance

This checkout does not contain the team's shared input package or full training-run artifacts. Data-dependent tests used the unchanged frozen data and loader from the original local workspace through a temporary test-only path override. The data were not copied into this repository; follow the root README to restore the shared package before running those tests yourself.

All three original result CSVs were byte-identical to the archived experiment's portable result bundle before translation. The macro confidence intervals needed for figure 3 were taken from that matching archived evaluation; they were not estimated by averaging per-drug intervals. Source and translated-table hashes are recorded in `results/experiment_summary.json`.

Original project files were backed up outside this repository before editing. English presentation changes do not constitute a new model experiment or new performance claims.
