"""Select XGBoost settings on validation, then evaluate three training seeds."""
from itertools import product
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from data_utils import load_features, load_responses, make_fingerprint_inputs
from evaluation import per_drug_metrics, summarize_per_drug

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [608, 718, 828]
SELECTION_SEED = 718
CANDIDATES = list(product([3, 5], [1, 5]))
EVALUATION_GROUPS = [
    "GDSC2_test", "CTRPv2_heldout_shared", "CTRPv2_naturally_new",
]
FIXED_PARAMETERS = {
    "objective": "reg:squarederror", "eval_metric": "rmse",
    "tree_method": "hist", "device": "cpu",
    "n_estimators": 3000, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.5,
    "reg_lambda": 1.0, "reg_alpha": 0.0, "max_bin": 128,
    "early_stopping_rounds": 50, "n_jobs": 8,
}


def fit_candidate(depth, child_weight, seed, X_train, y_train, X_val, y_val):
    print(f"Fitting seed={seed}, depth={depth}, min_child_weight={child_weight}", flush=True)
    started = perf_counter()
    model = XGBRegressor(
        max_depth=depth, min_child_weight=child_weight,
        random_state=seed, **FIXED_PARAMETERS,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
    values = model.evals_result()["validation_0"]["rmse"]
    score = float(np.sqrt(np.mean((y_val.astype(np.float64) - model.predict(X_val)) ** 2)))
    record = {
        "seed": seed, "max_depth": depth, "min_child_weight": child_weight,
        "best_rounds": model.best_iteration + 1, "fitted_rounds": len(values),
        "validation_rmse": score, "seconds": perf_counter() - started,
    }
    history = pd.DataFrame({"round": np.arange(1, len(values) + 1), "validation_rmse": values})
    print(f"Completed: {record}", flush=True)
    return model, record, history


def compare_references(per_drug, seed):
    records = []
    references = {
        "drug_mean": ROOT / "reports/drug_mean_per_drug.csv",
        "ridge": ROOT / "reports/ridge/per_drug.csv",
    }
    for name, path in references.items():
        reference = pd.read_csv(path)
        reference = reference.loc[reference["included_in_summary"]]
        for dataset in EVALUATION_GROUPS:
            eligible = per_drug.loc[
                per_drug["dataset"].eq(dataset) & per_drug["included_in_summary"]
            ]
            paired = eligible.merge(
                reference.loc[reference["dataset"].eq(dataset), ["drug_id", "rmse"]],
                on="drug_id", suffixes=("_xgboost", "_reference"), validate="one_to_one",
            )
            assert len(paired) == len(eligible)
            changes = (paired["rmse_xgboost"] - paired["rmse_reference"]).to_numpy()
            bootstrap = np.random.default_rng(718).choice(
                changes, size=(5000, len(changes)), replace=True,
            ).mean(axis=1)
            lower, upper = np.quantile(bootstrap, [0.025, 0.975])
            records.append({
                "seed": seed, "dataset": dataset, "reference": name,
                "drugs": len(paired), "reference_macro_rmse": paired["rmse_reference"].mean(),
                "rmse_change": changes.mean(), "rmse_change_ci_lower": lower,
                "rmse_change_ci_upper": upper,
            })
    return pd.DataFrame(records)


def main():
    reports = ROOT / "reports/xgboost"
    run_dir = ROOT / "runs/xgboost"
    reports.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    features = load_features()
    train = load_responses("GDSC2_train")
    validation = load_responses("GDSC2_validation")
    X_train, y_train = make_fingerprint_inputs(train, features)
    X_val, _ = make_fingerprint_inputs(validation, features)
    y_val = validation["response"].to_numpy(dtype=np.float64)
    print(f"Training input: {X_train.shape}; validation input: {X_val.shape}", flush=True)

    trials, histories = [], []
    best_model, best_score = None, np.inf
    for depth, child_weight in CANDIDATES:
        model, record, history = fit_candidate(
            depth, child_weight, SELECTION_SEED, X_train, y_train, X_val, y_val,
        )
        trials.append(record)
        history["max_depth"] = depth
        history["min_child_weight"] = child_weight
        history["seed"] = SELECTION_SEED
        histories.append(history)
        # Save completed candidates so the search remains inspectable during training.
        candidate_dir = run_dir / "search"
        candidate_dir.mkdir(exist_ok=True)
        model.save_model(candidate_dir / f"depth_{depth}_child_{child_weight}.ubj")
        pd.DataFrame(trials).to_csv(reports / "validation_search.csv", index=False)
        pd.concat(histories, ignore_index=True).to_csv(reports / "validation_history.csv", index=False)
        if record["validation_rmse"] < best_score:
            best_score, best_model, best_record = record["validation_rmse"], model, record.copy()

    depth, child_weight = best_record["max_depth"], best_record["min_child_weight"]
    search = pd.DataFrame(trials)
    search["selected"] = search["max_depth"].eq(depth) & search["min_child_weight"].eq(child_weight)
    search.to_csv(reports / "validation_search.csv", index=False)
    config = {
        "selection_seed": SELECTION_SEED, "training_seeds": SEEDS,
        "max_depth": depth, "min_child_weight": child_weight,
        "fixed_parameters": FIXED_PARAMETERS,
        "selection_metric": "overall GDSC2 validation RMSE",
        "refit_train_plus_validation": False,
    }
    (reports / "selected_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    seed_records = [best_record]
    models = {SELECTION_SEED: best_model}
    for seed in SEEDS:
        if seed == SELECTION_SEED:
            history = histories[CANDIDATES.index((depth, child_weight))][["round", "validation_rmse"]]
            model = best_model
        else:
            model, record, history = fit_candidate(
                depth, child_weight, seed, X_train, y_train, X_val, y_val,
            )
            models[seed] = model
            seed_records.append(record)
        seed_dir = reports / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        history.to_csv(seed_dir / "validation_history.csv", index=False)
        model_dir = run_dir / f"seed_{seed}"
        model_dir.mkdir(exist_ok=True)
        model.save_model(model_dir / "model.ubj")
        pd.DataFrame(seed_records).sort_values("seed").to_csv(reports / "seed_details.csv", index=False)
    best_model.save_model(run_dir / "model.ubj")
    del X_train, X_val

    # All settings are fixed before reading test and external response labels.
    prediction_groups = {seed: [] for seed in SEEDS}
    for dataset in EVALUATION_GROUPS:
        frame = load_responses(dataset)
        X, _ = make_fingerprint_inputs(frame, features)
        for seed in SEEDS:
            predicted = frame[["pair_id", "cell_id", "drug_id", "response"]].copy()
            predicted["dataset"] = dataset
            predicted["prediction"] = models[seed].predict(X)
            prediction_groups[seed].append(predicted[
                ["dataset", "pair_id", "cell_id", "drug_id", "response", "prediction"]
            ])
        del X

    summaries, comparisons = [], []
    for seed in SEEDS:
        predictions = pd.concat(prediction_groups[seed], ignore_index=True)
        per_drug = per_drug_metrics(predictions, train)
        summary = summarize_per_drug(per_drug)
        comparison = compare_references(per_drug, seed)
        seed_dir = reports / f"seed_{seed}"
        outputs = {"predictions.csv": predictions, "per_drug.csv": per_drug,
                   "summary.csv": summary, "comparisons.csv": comparison}
        for name, table in outputs.items():
            table.to_csv(seed_dir / name, index=False)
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
    print("Completed formal seeds 608, 718, and 828. SD uses ddof=1; predictions are not ensembled.", flush=True)


if __name__ == "__main__":
    main()
