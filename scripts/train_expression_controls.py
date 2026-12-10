"""Retrain drug-only and shuffled-expression MLP controls on the fixed splits."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_utils import DATA_DIR, load_features, load_responses
from evaluation import per_drug_metrics, summarize_per_drug
from mlp_model import FingerprintMLP
from train_mlp import (
    SEEDS, SELECTION_SEED, CANDIDATES, BATCH_SIZE, MAX_EPOCHS, PATIENCE,
    WEIGHT_DECAY, EVALUATION_GROUPS, save_model,
)

ROOT = Path(__file__).resolve().parents[1]


class DrugOnlyMLP(nn.Module):
    """Keep the fingerprint encoder and fit a head without cell features."""
    def __init__(self, dropout):
        super().__init__()
        self.drug_encoder = nn.Sequential(
            nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, expression, fingerprints):
        return self.prediction_head(self.drug_encoder(fingerprints)).squeeze(1)


def shuffled_expression(features, seed):
    """Shuffle whole cell profiles within cohorts, using registry identities only."""
    cells = pd.read_csv(DATA_DIR / "cells.csv")
    groups = {
        "GDSC2_train": cells.split.eq("train"),
        "GDSC2_validation": cells.split.eq("validation"),
        "GDSC2_test": cells.split.eq("test"),
        "CTRPv2_naturally_new": cells.evaluation_group.eq("naturally_new_cells"),
    }
    rng = np.random.default_rng(seed)
    donor_index = np.arange(len(features["expression"]))
    records = []
    for cohort, mask in groups.items():
        indices = np.sort(cells.loc[mask, "cell_index"].to_numpy())
        # A random permutation without self-matches; one donor per recipient.
        donors = rng.permutation(indices)
        while np.any(donors == indices):
            donors = rng.permutation(indices)
        donor_index[indices] = donors
        for cell, donor in zip(indices, donors):
            records.append({
                "seed": seed, "cohort": cohort, "cell_index": cell,
                "cell_id": features["cell_ids"][cell], "donor_cell_index": donor,
                "donor_cell_id": features["cell_ids"][donor],
            })
    # Shared CTRPv2 cells use the same indices/mapping as GDSC2 test cells.
    expression = features["expression"][donor_index].astype(np.float32, copy=False)
    return torch.from_numpy(expression), pd.DataFrame(records)


def predict(model, frame, expression, fingerprints):
    model.eval()
    drugs = frame["drug_index"].to_numpy()
    with torch.inference_mode():
        if isinstance(model, DrugOnlyMLP):
            # Predict once per drug to guarantee constant predictions within drug.
            return model(None, fingerprints).numpy()[drugs]
        cells = frame["cell_index"].to_numpy()
        values = []
        for start in range(0, len(frame), 1024):
            stop = start + 1024
            values.append(model(expression[cells[start:stop]], fingerprints[drugs[start:stop]]).numpy())
    return np.concatenate(values)


def fit_candidate(control, lr, dropout, seed, train, validation, expression, fingerprints):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = DrugOnlyMLP(dropout) if control == "drug_only" else FingerprintMLP(dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    cells = torch.from_numpy(train.cell_index.to_numpy())
    drugs = torch.from_numpy(train.drug_index.to_numpy())
    targets = torch.from_numpy(train.response.to_numpy(dtype=np.float32))
    val_targets = validation.response.to_numpy(dtype=np.float64)
    history = []
    best_rmse, waiting = np.inf, 0
    started = perf_counter()
    print(f"Fitting {control}: seed={seed}, learning_rate={lr}, dropout={dropout}", flush=True)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator)
        total_loss = 0.0
        for start in range(0, len(train), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            predicted = model(expression[cells[indices]], fingerprints[drugs[indices]])
            loss = nn.functional.mse_loss(predicted, targets[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        val_prediction = predict(model, validation, expression, fingerprints)
        val_rmse = float(np.sqrt(np.mean((val_targets - val_prediction) ** 2)))
        history.append({
            "epoch": epoch, "training_mse": total_loss / len(train),
            "validation_rmse": val_rmse, "seconds": perf_counter() - started,
        })
        if val_rmse < best_rmse:
            best_rmse, best_epoch, waiting = val_rmse, epoch, 0
            best_state = deepcopy(model.state_dict())
        else:
            waiting += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}: validation RMSE={val_rmse:.6f}; best={best_rmse:.6f} at {best_epoch}", flush=True)
        if waiting >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    record = {
        "control": control, "seed": seed, "learning_rate": lr, "dropout": dropout,
        "best_epoch": best_epoch, "fitted_epochs": epoch,
        "validation_rmse": best_rmse, "seconds": perf_counter() - started,
    }
    print(f"Completed: {record}", flush=True)
    return model, record, pd.DataFrame(history)


def compare_references(per_drug, seed):
    """Control minus reference RMSE; negative favors the control."""
    paths = {
        "drug_mean": ROOT / "reports/drug_mean_per_drug.csv",
        "full_mlp": ROOT / f"reports/mlp/seed_{seed}/per_drug.csv",
    }
    records = []
    for name, path in paths.items():
        reference = pd.read_csv(path)
        reference = reference.loc[reference.included_in_summary]
        for dataset in EVALUATION_GROUPS:
            eligible = per_drug.loc[per_drug.dataset.eq(dataset) & per_drug.included_in_summary]
            paired = eligible.merge(
                reference.loc[reference.dataset.eq(dataset), ["drug_id", "rmse"]],
                on="drug_id", suffixes=("_control", "_reference"), validate="one_to_one",
            )
            assert len(paired) == len(eligible)
            differences = (paired.rmse_control - paired.rmse_reference).to_numpy()
            bootstrap = np.random.default_rng(718).choice(
                differences, size=(5000, len(differences)), replace=True,
            ).mean(axis=1)
            lower, upper = np.quantile(bootstrap, [0.025, 0.975])
            records.append({
                "seed": seed, "dataset": dataset, "reference": name, "drugs": len(paired),
                "reference_macro_rmse": paired.rmse_reference.mean(),
                "rmse_change": differences.mean(),
                "rmse_change_ci_lower": lower, "rmse_change_ci_upper": upper,
            })
    return pd.DataFrame(records)


def run_control(control, features, train, validation, fingerprints):
    reports = ROOT / "reports/expression_controls" / control
    run_dir = ROOT / "runs/expression_controls" / control
    reports.mkdir(parents=True, exist_ok=True)
    expressions = {}
    for seed in SEEDS:
        if control == "shuffled_expression":
            expressions[seed], mapping = shuffled_expression(features, seed)
            seed_dir = reports / f"seed_{seed}"
            seed_dir.mkdir(exist_ok=True)
            mapping.to_csv(seed_dir / "expression_mapping.csv", index=False)
        else:
            expressions[seed] = torch.from_numpy(features["expression"])
    trials, histories = [], []
    best_score = np.inf
    for lr, dropout in CANDIDATES:
        model, record, history = fit_candidate(
            control, lr, dropout, SELECTION_SEED, train, validation,
            expressions[SELECTION_SEED], fingerprints,
        )
        trials.append(record)
        history = history.assign(learning_rate=lr, dropout=dropout, seed=SELECTION_SEED)
        histories.append(history)
        save_model(model, record, run_dir / "search" / f"lr_{lr}_dropout_{dropout}.pt")
        pd.DataFrame(trials).to_csv(reports / "validation_search.csv", index=False)
        pd.concat(histories, ignore_index=True).to_csv(reports / "validation_history.csv", index=False)
        if record["validation_rmse"] < best_score:
            best_score = record["validation_rmse"]
            best_model, best_record = model, record.copy()
    lr, dropout = best_record["learning_rate"], best_record["dropout"]
    search = pd.DataFrame(trials)
    search["selected"] = search.learning_rate.eq(lr) & search.dropout.eq(dropout)
    search.to_csv(reports / "validation_search.csv", index=False)
    config = {
        "control": control, "selection_seed": SELECTION_SEED, "training_seeds": SEEDS,
        "learning_rate": lr, "dropout": dropout,
        "expression_encoder": None if control == "drug_only" else [5000, 256, 128],
        "drug_encoder": [2048, 256, 128],
        "prediction_head": [128 if control == "drug_only" else 256, 128, 1],
        "trainable_parameters": sum(p.numel() for p in best_model.parameters()),
        "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY,
        "selection_metric": "overall GDSC2 validation RMSE",
        "refit_train_plus_validation": False, "torch_version": torch.__version__,
        "device": "cpu", "cpu_threads": 8,
        "shuffle": None if control == "drug_only" else {
            "unit": "whole cell expression vector", "seed": "same as training seed",
            "cohorts": ["GDSC2_train", "GDSC2_validation", "GDSC2_test", "CTRPv2_naturally_new"],
            "permutation": "one-to-one within cohort, without self-matches",
            "heldout_shared": "reuse GDSC2 test-cell mapping",
            "fixed_across": "all response rows, epochs, and tuning candidates for a seed",
        },
    }
    (reports / "selected_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    models, seed_records = {}, []
    for seed in SEEDS:
        if seed == SELECTION_SEED:
            model, record = best_model, best_record.copy()
            history = histories[CANDIDATES.index((lr, dropout))][
                ["epoch", "training_mse", "validation_rmse", "seconds"]
            ]
        else:
            model, record, history = fit_candidate(
                control, lr, dropout, seed, train, validation, expressions[seed], fingerprints,
            )
        models[seed] = model
        seed_records.append(record)
        seed_dir = reports / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        history.to_csv(seed_dir / "training_history.csv", index=False)
        save_model(model, record, run_dir / f"seed_{seed}/model.pt")
        pd.DataFrame(seed_records).to_csv(reports / "seed_details.csv", index=False)

    # Evaluation labels are first read after this control's settings/checkpoints are fixed.
    predictions_by_seed = {seed: [] for seed in SEEDS}
    for dataset in EVALUATION_GROUPS:
        frame = load_responses(dataset)
        for seed in SEEDS:
            output = frame[["pair_id", "cell_id", "drug_id", "response"]].copy()
            output["dataset"] = dataset
            output["prediction"] = predict(models[seed], frame, expressions[seed], fingerprints)
            predictions_by_seed[seed].append(output[
                ["dataset", "pair_id", "cell_id", "drug_id", "response", "prediction"]
            ])
    summaries, comparisons = [], []
    for seed in SEEDS:
        predictions = pd.concat(predictions_by_seed[seed], ignore_index=True)
        per_drug = per_drug_metrics(predictions, train)
        summary = summarize_per_drug(per_drug)
        comparison = compare_references(per_drug, seed)
        for name, table in {
            "predictions.csv": predictions, "per_drug.csv": per_drug,
            "summary.csv": summary, "comparisons.csv": comparison,
        }.items():
            table.to_csv(reports / f"seed_{seed}" / name, index=False)
            if seed == SELECTION_SEED:
                table.to_csv(reports / name, index=False)
        summaries.append(summary.assign(seed=seed))
        comparisons.append(comparison)
    by_seed = pd.concat(summaries, ignore_index=True)
    by_seed.to_csv(reports / "summary_by_seed.csv", index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(reports / "comparisons_by_seed.csv", index=False)
    stability = by_seed.groupby("dataset", sort=False).agg(
        seeds=("seed", "nunique"), drugs=("drugs", "first"), response_pairs=("response_pairs", "first"),
        macro_rmse_mean=("macro_rmse", "mean"), macro_rmse_sd=("macro_rmse", "std"),
        macro_spearman_mean=("macro_spearman", "mean"), macro_spearman_sd=("macro_spearman", "std"),
    ).reset_index()
    stability.to_csv(reports / "stability_summary.csv", index=False)
    print(stability.to_string(index=False), flush=True)
    print(f"Formal {control} seeds 608, 718, 828 completed. No prediction ensemble.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", choices=["drug_only", "shuffled_expression", "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    features = load_features()
    fingerprints = torch.from_numpy(features["fingerprints"].astype(np.float32))
    train = load_responses("GDSC2_train")
    validation = load_responses("GDSC2_validation")
    controls = ["drug_only", "shuffled_expression"] if args.control == "both" else [args.control]
    for control in controls:
        run_control(control, features, train, validation, fingerprints)


if __name__ == "__main__":
    main()
