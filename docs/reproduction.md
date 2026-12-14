# Reproduce the analysis

Run commands from the repository root. Rerun model fitting and analysis in a separate clone because those commands write into `reports/`. The distribution includes completed predictions and reports. Data, local environments, and model checkpoints are generated locally.

## Inspect the saved results

Open the [model comparison](../reports/model_comparison/README.md), [expression controls](../reports/expression_controls/README.md), [matched transfer](../reports/matched_transfer/README.md), or [exploratory drug-class results](../reports/drug_class/README.md). This route needs no Python environment or data download. The [data overview](data.md) defines the cohorts and features.

## Generate the report figures

Activate the [model environment](#set-up-the-model-environment) and run this command from the repository root. The script reads the committed model settings and tables in `reports/`.

```sh
python scripts/plot_report_figures.py --out report_figures
```

The command writes `Figure_1_models`, `Figure_2_matched`, and `Figure_S1_cohorts` in PDF, SVG, and PNG formats. Use `--out` to choose another output directory.

## Prepare the data

Follow [Rebuild or verify the model data](../preprocessing/README.md). Use its separate preprocessing environment to verify the team's bundle or rebuild from the pinned DrEval source. Both routes put the verified bundle at `data/shared_data_v1/`.

## Set up the model environment

Use Python 3.12. If the preprocessing environment is active, deactivate it before setting up this environment.

```sh
python --version
python -m venv .venv/models
```

Activate it with `source .venv/models/bin/activate` on macOS or Linux, or `.\.venv\models\Scripts\Activate.ps1` in PowerShell. Install the pinned dependencies in the active environment.

```sh
python -m pip install -r requirements.txt
python -m pip check
```

## Reproduce model fitting and predictions

With the model environment active and data verified, run the commands below in dependency order.

```sh
python scripts/explore_data.py
python scripts/drug_mean_baseline.py
python scripts/train_ridge.py
python scripts/train_xgboost.py
python scripts/train_mlp.py
python scripts/train_gnn.py
python scripts/train_expression_controls.py
```

Later steps read earlier reports for paired comparisons. The drug mean precedes Ridge and the learned models, Ridge is a reference for the later models, and the full MLP precedes its expression controls. Trained weights go under `runs/`. Saved predictions, metrics, and training histories go under `reports/`. The XGBoost command uses the final 3,000-round search. The [1,000-round experiment](../reports/xgboost/initial_1000/README.md) is retained as historical context.

## Regenerate analyses and figures

With the model environment active, use either the committed or newly generated model reports. The first commands read the saved summaries, validation histories, and expression-control comparisons.

```sh
python scripts/compare_models.py
python scripts/plot_xgboost_results.py
python scripts/plot_mlp_results.py
python scripts/plot_gnn_results.py
python scripts/plot_expression_controls.py
```

The transfer analysis additionally needs the verified data bundle, saved predictions, and committed [annotation inputs](../metadata/README.md). It produces both the exact matched-pair analysis and the exploratory class analysis. The plot command can also run directly on the committed transfer tables.

```sh
python scripts/analyze_transfer.py
python scripts/plot_transfer_results.py
```
