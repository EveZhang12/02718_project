# 02-718 Computational Medicine project

This checkout contains **Model 2**, the molecular-fingerprint MLP with a gene-expression encoder, and its original GDSC2 evaluation results.

| Path | Purpose |
|---|---|
| `model2/model/` | Data adapter, neural network, training, evaluation, metrics, and formal environment specification |
| `model2/configs/model2_full_training.json` | Original formal training settings, with English keys and descriptions |
| `model2/tests/` | Eight checks for feature alignment, training, checkpoint loading, early stopping, and paired statistics |
| `model2/scripts/export_model2_results.py` | Recreate English result figures from saved tables, without retraining |
| `model2/results/` | English figures, exact result tables, experiment summary, and a short explanation |
| `model2/model2_current_architecture.png` / `.svg` | English diagram of the actual trained architecture |

Start with the [results explanation](model2/results/README.md) and [model architecture](model2/model2_current_architecture.png).

## Model and evaluation

The expression branch is `5000 → 256 → 128`; the drug-fingerprint branch is `2048 → 256 → 128`. Their embeddings are concatenated and passed through `256 → 128 → 1`. ReLU activations introduce nonlinearity; dropout probability is 0.1 during training. The model has 1,903,617 trainable parameters and predicts `ln(IC50 / 1 µM)`.

The original run used a frozen cell-line split, training-only expression preprocessing, MSE loss, AdamW, seed 718, and batch size 128. It completed 28 epochs and selected epoch 13 using validation RMSE. Test evaluation reports pooled and per-drug metrics, a training-only drug-mean baseline, and paired cell-line bootstrap intervals. Translation and figure regeneration do not change these results.

## Recreate English figures

From the repository root, using an environment with the packages in `model2/model/environment_full_training.yml`:

```powershell
python model2/scripts/export_model2_results.py --results-dir model2/results --output-dir model2/results_reexport
```

The output directory must be new. The script reads only saved result tables and metadata. It writes English PNG and SVG figures and copies the numerical tables; it does not train a model.

## Training and tests

This checkout does not include the shared input data, `load_shared_data.py`, trained checkpoints, or full run artifacts. To use training or data-dependent tests, restore the team's **complete unchanged shared package** as:

```text
model2/data/
  load_shared_data.py
  shared_data_v1/
    manifest.json
    ...all frozen package files...
```

The loader checks every file listed in the manifest; do not copy only a subset or recreate the split independently. The current package layout uses `model2.model` in Python imports and commands:

```powershell
python -m unittest discover -s model2/tests -v
python -m model2.model.train --smoke --output-dir model2/runs/smoke_new
python -m model2.model.train --train --config model2/configs/model2_full_training.json --output-dir model2/runs/full_new
python -m model2.model.evaluate --run-dir model2/runs/full_new --bootstrap 1000
python model2/scripts/export_model2_results.py --run-dir model2/runs/full_new --output-dir model2/results_full_new
```

Training writes English configuration/log fields and filenames. Evaluation likewise writes English tables and JSON fields; its schema matches the export script. Historical Chinese-format run folders are not automatically migrated. No test or external labels are used for fitting or selecting a checkpoint. CTRPv2 external evaluation and a full comparison of all proposal models remain separate project experiments.
