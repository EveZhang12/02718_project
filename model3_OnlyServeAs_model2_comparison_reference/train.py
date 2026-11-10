"""Independent Model 3 training using training and validation labels only, with Model 2's learning and selection rules."""
import argparse
from dataclasses import asdict
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from model2.metrics import regression_metrics, per_drug_metrics
from model2.model import FingerprintExpressionMLP, ModelConfig as FingerprintConfig
from model2.train import TrainConfig, digest, seed_everything
from .data import Model3Data
from .model import GraphExpressionModel, ModelConfig

ROOT = Path(__file__).resolve().parents[1]


def feature_signature(data):
    names = ["cells.csv", "drugs.csv", "expression_features.npz", "expression_preprocessor.npz",
             "drug_graphs.npz", "chemical_feature_schema.json"]
    return {name: digest(data.shared.root / name) for name in names}


def initialize_model(config, seed):
    # Share the architecture and untrained initialization, never Model 2's learned weights.
    seed_everything(seed, torch.get_num_threads())
    reference = FingerprintExpressionMLP(FingerprintConfig(
        expression_dim=config.expression_dim, encoder_hidden=config.encoder_hidden,
        embedding_dim=config.embedding_dim, head_hidden=config.head_hidden, dropout=config.dropout))
    model = GraphExpressionModel(config)
    for name in ["expression_encoder", "prediction_head"]:
        getattr(model, name).load_state_dict(getattr(reference, name).state_dict())
    return model


@torch.no_grad()
def predict(model, data, rows, batch_size=256):
    """Predict without requiring experimental targets, preserve input order, and disable dropout for validation and inference."""
    if batch_size < 1:
        raise ValueError("Prediction batch size must be positive.")
    model.eval()
    # With fixed parameters, encode all registered drug graphs once without reading response labels.
    device = next(model.parameters()).device
    all_graphs = data.pack_graphs(np.arange(len(data.graphs))).to(device)
    drug_features = model.drug_encoder(all_graphs)
    predictions = []
    for start in range(0, len(rows), batch_size):
        group = rows.iloc[start:start+batch_size].copy()
        group["response"] = 0.0
        ci, di, _ = data.indexed_tensors(group)
        cell = model.expression_encoder(data.expression[ci].to(device))
        p = model.prediction_head(torch.cat([cell, drug_features[di.to(device)]], dim=-1)).squeeze(-1)
        predictions.append(p.cpu().numpy())
    values = np.concatenate(predictions) if predictions else np.empty(0)
    if not np.isfinite(values).all():
        raise ValueError("Model predictions contain nonfinite values.")
    ids = rows.pair_id.to_numpy() if "pair_id" in rows else (rows.cell_id + "|" + rows.drug_id).to_numpy()
    return pd.DataFrame({"pair_id": ids, "prediction": values})


def load_checkpoint(path, data):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_family") != "model3_gine" or checkpoint["feature_signature"] != feature_signature(data):
        raise ValueError("The checkpoint is not Model 3, or graph features/preprocessing differ from training.")
    model = GraphExpressionModel(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def fit(data, output_dir, config=TrainConfig(), model_config=ModelConfig(), smoke=True, plan_path=None):
    if smoke and (config.train_limit is None or config.validation_limit is None or config.train_limit > 512
                  or config.validation_limit > 256 or config.epochs > 3):
        raise ValueError("Smoke tests are limited to 512 training records, 256 validation records, and 3 epochs.")
    if (data.expression.shape[1] != model_config.expression_dim
            or data.graphs[0]["x"].shape[1] != model_config.atom_dim
            or data.graphs[0]["edge_attr"].shape[1] != model_config.bond_dim):
        raise ValueError("Model input dimensions do not match the frozen features.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    if plan_path:
        shutil.copy2(plan_path, output_dir / "preregistered_plan.json")
    sources = list((ROOT / "model3").glob("*.py")) + [ROOT / "model2" / name for name in
                ["model.py", "data.py", "train.py", "metrics.py", "evaluate.py"]] + [ROOT / "data/load_shared_data.py"]
    source_hashes = {}
    for source in sources:
        relative = source.relative_to(ROOT)
        source_hashes[relative.as_posix()] = digest(source)
        target = output_dir / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    started = time.perf_counter()
    seed_everything(config.seed, config.threads)
    full_train, full_val = data.development_rows()

    def subset(rows, limit):
        return (rows.sample(n=min(limit, len(rows)), random_state=config.seed)
                if limit is not None else rows).reset_index(drop=True)

    train, val = subset(full_train, config.train_limit), subset(full_val, config.validation_limit)
    model = initialize_model(model_config, config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    ci, di, y = data.indexed_tensors(train)
    loader = DataLoader(np.arange(len(train)), batch_size=config.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(config.seed))
    signature = feature_signature(data)
    history, best, stale, updates, gradients, changed = [], float("inf"), 0, 0, {}, {}
    header = {"model": "Model 3: molecular GINE with an expression encoder", "n_training_records": len(train), "n_validation_records": len(val),
              "seed": config.seed, "batch_size": config.batch_size, "max_epochs": config.epochs,
              "patience": config.patience, "device": "CPU", "python_executable": sys.executable}
    (output_dir / "training_config.json").write_text(json.dumps({"summary": header, "training": asdict(config),
        "model": model_config.to_dict(), "feature_signature": signature}, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "graph_data_validation.json").write_text(json.dumps(data.graph_validation, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(header, ensure_ascii=False), flush=True)
    for epoch in range(1, config.epochs+1):
        epoch_start = time.perf_counter()
        model.train()
        total, n = 0., 0
        for index in loader:
            optimizer.zero_grad(set_to_none=True)
            graphs = data.pack_graphs(di[index].numpy())
            p = model(data.expression[ci[index]], graphs)
            loss = nn.functional.mse_loss(p, y[index])
            if not torch.isfinite(loss):
                raise ValueError("Training loss is nonfinite.")
            loss.backward()
            if not gradients:
                before = {}
                for name in ["expression_encoder", "drug_encoder", "prediction_head"]:
                    parameters = list(getattr(model, name).parameters())
                    finite = all(v.grad is not None and torch.isfinite(v.grad).all() for v in parameters)
                    norm = float(torch.sqrt(sum(v.grad.square().sum() for v in parameters)))
                    gradients[name] = {"finite_gradients": bool(finite), "gradient_norm": norm}
                    if not finite or norm <= 0:
                        raise ValueError(f"Module {name} has invalid gradients.")
                    before[name] = parameters[0].detach().clone()
            optimizer.step()
            if not changed:
                changed = {name: not torch.equal(value, next(getattr(model, name).parameters()).detach())
                           for name, value in before.items()}
                if not all(changed.values()):
                    raise ValueError("Some modules did not update their parameters.")
            updates += 1
            total += float(loss.detach()) * len(index)
            n += len(index)
        scores = regression_metrics(val.response, predict(model, data, val, config.batch_size).prediction)
        history.append({"epoch": epoch, "train_mse": total/n, "validation": scores})
        improved = scores["rmse"] < best - config.min_delta
        stale = 0 if improved else stale + 1
        if improved:
            best = scores["rmse"]
            torch.save({"model_family": "model3_gine", "state_dict": model.state_dict(),
                        "model_config": model_config.to_dict(), "train_config": asdict(config),
                        "feature_signature": signature, "epoch": epoch, "smoke_test_only": smoke}, output_dir / "best.pt")
        status = {"epoch": epoch, "train_mse": total/n, "validation_rmse": scores["rmse"],
                  "validation_pooled_spearman": scores["spearman"], "updated_best_model": improved,
                  "epochs_without_improvement": stale, "epoch_seconds": round(time.perf_counter()-epoch_start, 3)}
        with (output_dir / "training_log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(status, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"Model 3 epoch {epoch}/{config.epochs} | training MSE={total/n:.5f} | "
              f"validation_rmse={scores['rmse']:.5f} | {status['epoch_seconds']:.1f} s" +
              (" | saved best model" if improved else ""), flush=True)
        if config.patience is not None and stale >= config.patience:
            print(f"Early stopping after {config.patience} consecutive epochs without validation improvement.", flush=True)
            break
    model = load_checkpoint(output_dir / "best.pt", data)
    predictions = predict(model, data, val.drop(columns="response"), config.batch_size)
    restored = predict(load_checkpoint(output_dir / "best.pt", data), data, val, config.batch_size)
    assert np.array_equal(predictions.prediction, restored.prediction), "Predictions differ after saving and reloading the checkpoint."
    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=True)
    predictions.assign(cell_id=val.cell_id.to_numpy(), drug_id=val.drug_id.to_numpy(),
                       response=val.response.to_numpy()).to_csv(output_dir / "validation_predictions.csv", index=False)
    per_drug_metrics(val, predictions.prediction.to_numpy(), train.groupby("drug_id").cell_id.nunique().to_dict()).to_csv(
        output_dir / "validation_per_drug.csv", index=False)
    train[["pair_id", "cell_id", "drug_id"]].to_csv(output_dir / "train_sample_ids.csv", index=False)
    val[["pair_id", "cell_id", "drug_id"]].to_csv(output_dir / "validation_sample_ids.csv", index=False)
    result = {"model_family": "model3_gine", "smoke_test_only": smoke, "model_config": model_config.to_dict(),
              "train_config": asdict(config), "parameters": sum(p.numel() for p in model.parameters()),
              "training_rows": len(train), "training_cells": train.cell_id.nunique(), "training_drugs": train.drug_id.nunique(),
              "validation_rows": len(val), "validation_cells": val.cell_id.nunique(), "validation_drugs": val.drug_id.nunique(),
              "history": history, "selected_epoch": checkpoint["epoch"], "epochs_completed": len(history),
              "optimizer_updates": updates, "stopped_early": len(history) < config.epochs,
              "elapsed_seconds": time.perf_counter()-started, "python_executable": sys.executable,
              "validation_metrics": regression_metrics(val.response, predictions.prediction),
              "first_step_gradients": gradients, "first_step_parameters_changed": changed, "checkpoint_roundtrip": True,
              "feature_signature": signature, "source_sha256": source_hashes,
              "data_manifest_sha256": digest(data.shared.root / "manifest.json"),
              "environment": {"python": platform.python_version(), **{m: metadata.version(m) for m in
                              ["numpy", "pandas", "scipy", "torch", "matplotlib"]}},
              "field_descriptions": {"selected_epoch": "Epoch selected by pooled validation RMSE", "epochs_completed": "Number of epochs completed",
                           "parameters": "n_trainable_parameters", "optimizer_updates": "optimizer_updates", "smoke_test_only": "Whether this is only a small-sample smoke test",
                           "source_sha256": "Content hashes of Model 3 and its directly reused source files", "history": "Per-epoch training MSE, validation RMSE, and Spearman correlation",
                           "checkpoint_roundtrip": "Whether predictions match exactly after saving and reloading"}}
    (output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Small-sample smoke test only")
    mode.add_argument("--train", action="store_true", help="Full training")
    parser.add_argument("--config", type=Path, default=ROOT / "model3/configs/gdsc2_comparable.json")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/shared_data_v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.config.read_text(encoding="utf-8"))
    config = TrainConfig(**plan["training"]) if args.train else TrainConfig(epochs=2, batch_size=128, threads=4)
    fit(Model3Data(args.data_root), args.output_dir, config, ModelConfig(**plan["model"]), smoke=args.smoke, plan_path=args.config)


if __name__ == "__main__":
    main()
