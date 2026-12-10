"""Tune the molecular GNN on validation and evaluate three training seeds."""
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_utils import load_features, load_responses
from evaluation import per_drug_metrics, summarize_per_drug
from gnn_model import MolecularGNN, make_graph_tensors

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [608, 718, 828]
SELECTION_SEED = 718
CANDIDATES = list(product([0.001, 0.0003], [0.1, 0.3]))
BATCH_SIZE = 256
MAX_EPOCHS = 200
PATIENCE = 20
WEIGHT_DECAY = 0.0001
EVALUATION_GROUPS = [
    "GDSC2_test", "CTRPv2_heldout_shared", "CTRPv2_naturally_new",
]


def predict(model, frame, expression, graphs):
    cells = torch.from_numpy(frame["cell_index"].to_numpy())
    drugs = torch.from_numpy(frame["drug_index"].to_numpy())
    values = []
    model.eval()
    with torch.inference_mode():
        # Weights and dropout are fixed in evaluation: encode each molecule once.
        drug_embeddings = model.drug_encoder(graphs)
        for start in range(0, len(frame), 1024):
            stop = start + 1024
            cell = model.expression_encoder(expression[cells[start:stop]])
            drug = drug_embeddings[drugs[start:stop]]
            values.append(model.prediction_head(torch.cat([cell, drug], dim=1)).squeeze(1).numpy())
    return np.concatenate(values)


def fit_candidate(lr, dropout, seed, train, validation, expression, graphs):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = MolecularGNN(dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.MSELoss()
    cells = torch.from_numpy(train["cell_index"].to_numpy())
    drugs = torch.from_numpy(train["drug_index"].to_numpy())
    targets = torch.from_numpy(train["response"].to_numpy(dtype=np.float32))
    val_targets = validation["response"].to_numpy(dtype=np.float64)
    history = []
    best_rmse, best_epoch, waiting = np.inf, 0, 0
    started = perf_counter()
    print(f"Fitting seed={seed}, learning_rate={lr}, dropout={dropout}", flush=True)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator)
        total_loss = 0.0
        for start in range(0, len(train), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            predicted = model(expression[cells[indices]], drugs[indices], graphs)
            loss = criterion(predicted, targets[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        val_prediction = predict(model, validation, expression, graphs)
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
        "seed": seed, "learning_rate": lr, "dropout": dropout,
        "best_epoch": best_epoch, "fitted_epochs": epoch,
        "validation_rmse": best_rmse, "seconds": perf_counter() - started,
    }
    print(f"Completed: {record}", flush=True)
    return model, record, pd.DataFrame(history)


def save_model(model, record, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **record}, path)


def compare_references(per_drug, seed):
    paths = {
        "drug_mean": ROOT / "reports/drug_mean_per_drug.csv",
        "ridge": ROOT / "reports/ridge/per_drug.csv",
        "xgboost": ROOT / f"reports/xgboost/seed_{seed}/per_drug.csv",
        "mlp": ROOT / f"reports/mlp/seed_{seed}/per_drug.csv",
    }
    records = []
    for name, path in paths.items():
        reference = pd.read_csv(path)
        reference = reference.loc[reference.included_in_summary]
        for dataset in EVALUATION_GROUPS:
            eligible = per_drug.loc[per_drug.dataset.eq(dataset) & per_drug.included_in_summary]
            paired = eligible.merge(
                reference.loc[reference.dataset.eq(dataset), ["drug_id", "rmse"]],
                on="drug_id", suffixes=("_gnn", "_reference"), validate="one_to_one",
            )
            assert len(paired) == len(eligible)
            differences = (paired.rmse_gnn - paired.rmse_reference).to_numpy()
            bootstrap = np.random.default_rng(718).choice(
                differences, size=(5000, len(differences)), replace=True,
            ).mean(axis=1)
            lower, upper = np.quantile(bootstrap, [0.025, 0.975])
            records.append({
                "seed": seed, "dataset": dataset, "reference": name,
                "drugs": len(paired), "reference_macro_rmse": paired.rmse_reference.mean(),
                "rmse_change": differences.mean(),
                "rmse_change_ci_lower": lower, "rmse_change_ci_upper": upper,
            })
    return pd.DataFrame(records)


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    reports = ROOT / "reports/gnn"
    run_dir = ROOT / "runs/gnn"
    reports.mkdir(parents=True, exist_ok=True)
    features = load_features()
    expression = torch.from_numpy(features["expression"].astype(np.float32, copy=False))
    graphs = make_graph_tensors(features["graphs"])
    train = load_responses("GDSC2_train")
    validation = load_responses("GDSC2_validation")
    trials, histories = [], []
    best_score = np.inf
    for lr, dropout in CANDIDATES:
        model, record, history = fit_candidate(
            lr, dropout, SELECTION_SEED, train, validation, expression, graphs,
        )
        trials.append(record)
        history["learning_rate"] = lr
        history["dropout"] = dropout
        history["seed"] = SELECTION_SEED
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
        "selection_seed": SELECTION_SEED, "training_seeds": SEEDS,
        "learning_rate": lr, "dropout": dropout,
        "expression_encoder": [5000, 256, 128],
        "drug_encoder": {"kind": "bond-aware mean message passing",
                         "atom_features": 53, "bond_features": 14,
                         "hidden_width": 64, "message_layers": 2,
                         "pooling": "mean", "embedding_width": 128},
        "prediction_head": [256, 128, 1],
        "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY,
        "selection_metric": "overall GDSC2 validation RMSE",
        "refit_train_plus_validation": False,
        "torch_version": torch.__version__, "device": "cpu", "cpu_threads": 8,
    }
    (reports / "selected_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    models = {}
    seed_records = []
    for seed in SEEDS:
        if seed == SELECTION_SEED:
            model, record = best_model, best_record.copy()
            history = histories[CANDIDATES.index((lr, dropout))][
                ["epoch", "training_mse", "validation_rmse", "seconds"]
            ]
        else:
            model, record, history = fit_candidate(
                lr, dropout, seed, train, validation, expression, graphs,
            )
        models[seed] = model
        seed_records.append(record)
        seed_dir = reports / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        history.to_csv(seed_dir / "training_history.csv", index=False)
        save_model(model, record, run_dir / f"seed_{seed}/model.pt")
        pd.DataFrame(seed_records).to_csv(reports / "seed_details.csv", index=False)

    # No test or external labels are used before settings and best checkpoints are fixed.
    prediction_groups = {seed: [] for seed in SEEDS}
    for dataset in EVALUATION_GROUPS:
        frame = load_responses(dataset)
        for seed in SEEDS:
            output = frame[["pair_id", "cell_id", "drug_id", "response"]].copy()
            output["dataset"] = dataset
            output["prediction"] = predict(models[seed], frame, expression, graphs)
            prediction_groups[seed].append(output[
                ["dataset", "pair_id", "cell_id", "drug_id", "response", "prediction"]
            ])
    summaries, comparisons = [], []
    for seed in SEEDS:
        predictions = pd.concat(prediction_groups[seed], ignore_index=True)
        per_drug = per_drug_metrics(predictions, train)
        summary = summarize_per_drug(per_drug)
        comparison = compare_references(per_drug, seed)
        outputs = {"predictions.csv": predictions, "per_drug.csv": per_drug,
                   "summary.csv": summary, "comparisons.csv": comparison}
        for name, table in outputs.items():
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
    print("Formal GNN seeds 608, 718, and 828 completed. No prediction ensemble.", flush=True)


if __name__ == "__main__":
    main()
