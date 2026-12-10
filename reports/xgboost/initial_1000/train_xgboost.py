"""Tune a small XGBoost grid on validation and evaluate the selected model."""
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from data_utils import load_features, load_responses, make_fingerprint_inputs
from evaluation import per_drug_metrics, summarize_per_drug

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = list(product([3, 5], [1, 5]))
EVALUATION_GROUPS = [
    "GDSC2_test", "CTRPv2_heldout_shared", "CTRPv2_naturally_new",
]
FIXED_PARAMETERS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "device": "cpu",
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.5,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "max_bin": 128,
    "early_stopping_rounds": 50,
    "random_state": 718,
    "n_jobs": 8,
}


def main():
    reports = ROOT / "reports/xgboost"
    run_dir = ROOT / "runs/xgboost"
    reports.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    features = load_features()
    train = load_responses("GDSC2_train")
    validation = load_responses("GDSC2_validation")
    X_train, y_train = make_fingerprint_inputs(train, features)
    X_validation, y_validation = make_fingerprint_inputs(validation, features)
    print(f"Training input: {X_train.shape}; validation input: {X_validation.shape}", flush=True)

    trials = []
    histories = []
    best_model = None
    best_score = np.inf
    for depth, child_weight in CANDIDATES:
        print(f"Fitting depth={depth}, min_child_weight={child_weight}", flush=True)
        started = perf_counter()
        model = XGBRegressor(
            max_depth=depth, min_child_weight=child_weight, **FIXED_PARAMETERS
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_validation, y_validation)], verbose=100,
        )
        predicted = model.predict(X_validation)
        rmse = np.sqrt(np.mean(
            (validation["response"].to_numpy() - predicted) ** 2
        ))
        history = model.evals_result()["validation_0"]["rmse"]
        trials.append({
            "max_depth": depth,
            "min_child_weight": child_weight,
            "best_rounds": model.best_iteration + 1,
            "fitted_rounds": len(history),
            "validation_rmse": rmse,
            "seconds": perf_counter() - started,
        })
        histories.extend({
            "max_depth": depth, "min_child_weight": child_weight,
            "round": index + 1, "validation_rmse": value,
        } for index, value in enumerate(history))
        # Candidate order breaks exact ties in favor of the earlier setting.
        if rmse < best_score:
            best_score = rmse
            best_model = model
        print(
            f"Best rounds={model.best_iteration + 1}; validation RMSE={rmse:.6f}",
            flush=True,
        )

    search = pd.DataFrame(trials)
    selected = best_model.get_params()
    search["selected"] = (
        search["max_depth"].eq(selected["max_depth"])
        & search["min_child_weight"].eq(selected["min_child_weight"])
    )
    search.to_csv(reports / "validation_search.csv", index=False)
    pd.DataFrame(histories).to_csv(reports / "validation_history.csv", index=False)
    best_model.save_model(run_dir / "model.ubj")
    print(
        f"Selected depth={selected['max_depth']}, "
        f"min_child_weight={selected['min_child_weight']}, "
        f"best rounds={best_model.best_iteration + 1}; no train+validation refit.",
        flush=True,
    )
    del X_train, X_validation

    # Test and external labels are read only after model selection is fixed.
    predictions = []
    for dataset in EVALUATION_GROUPS:
        frame = load_responses(dataset)
        X, _ = make_fingerprint_inputs(frame, features)
        frame["prediction"] = best_model.predict(X)
        frame["dataset"] = dataset
        predictions.append(frame[
            ["dataset", "pair_id", "cell_id", "drug_id", "response", "prediction"]
        ])
        del X
    predictions = pd.concat(predictions, ignore_index=True)
    per_drug = per_drug_metrics(predictions, train)
    summary = summarize_per_drug(per_drug)
    predictions.to_csv(reports / "predictions.csv", index=False)
    per_drug.to_csv(reports / "per_drug.csv", index=False)
    summary.to_csv(reports / "summary.csv", index=False)

    references = {
        "drug_mean": ROOT / "reports/drug_mean_per_drug.csv",
        "ridge": ROOT / "reports/ridge/per_drug.csv",
    }
    comparisons = []
    for reference_name, path in references.items():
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
            rng = np.random.default_rng(718)
            bootstrap_changes = rng.choice(
                changes, size=(5000, len(changes)), replace=True
            ).mean(axis=1)
            lower, upper = np.quantile(bootstrap_changes, [0.025, 0.975])
            comparisons.append({
                "dataset": dataset,
                "reference": reference_name,
                "drugs": len(paired),
                "reference_macro_rmse": paired["rmse_reference"].mean(),
                "rmse_change": changes.mean(),
                "rmse_change_ci_lower": lower,
                "rmse_change_ci_upper": upper,
            })
    pd.DataFrame(comparisons).to_csv(reports / "comparisons.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"), flush=True)
    print("Formal results for seed 718; three-seed stability analysis remains a later step.", flush=True)


if __name__ == "__main__":
    main()
