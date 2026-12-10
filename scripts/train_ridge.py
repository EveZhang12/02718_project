"""Select Ridge regularization on GDSC2 validation, then evaluate test groups."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from data_utils import load_features, load_responses, make_fingerprint_inputs
from evaluation import per_drug_metrics, summarize_per_drug

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
EVALUATION_GROUPS = [
    "GDSC2_test", "CTRPv2_heldout_shared", "CTRPv2_naturally_new",
]


def main():
    reports = ROOT / "reports/ridge"
    run_dir = ROOT / "runs/ridge"
    reports.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    features = load_features()
    train = load_responses("GDSC2_train")
    validation = load_responses("GDSC2_validation")
    X_train, _ = make_fingerprint_inputs(train, features)
    X_train = X_train.astype(np.float64)
    y_train = train["response"].to_numpy(dtype=np.float64)
    X_validation, _ = make_fingerprint_inputs(validation, features)
    X_validation = X_validation.astype(np.float64)
    print(f"Training input: {X_train.shape}; validation input: {X_validation.shape}", flush=True)

    trials = []
    best_model = None
    best_score = np.inf
    for alpha in ALPHAS:
        print(f"Fitting alpha={alpha:g}", flush=True)
        started = perf_counter()
        model = Ridge(alpha=alpha, solver="lsqr", tol=1e-8, max_iter=3000)
        model.fit(X_train, y_train)
        iterations = int(model.n_iter_[0])
        assert iterations < 3000, "Ridge reached the solver iteration limit."
        predicted = model.predict(X_validation)
        rmse = np.sqrt(np.mean((validation["response"].to_numpy() - predicted) ** 2))
        trials.append({
            "alpha": alpha, "validation_rmse": rmse,
            "solver_iterations": iterations, "seconds": perf_counter() - started,
        })
        if rmse < best_score or (rmse == best_score and alpha > best_model.alpha):
            best_score = rmse
            best_model = model
        print(f"Validation RMSE={rmse:.6f}; iterations={iterations}", flush=True)

    search = pd.DataFrame(trials)
    search["selected"] = search["alpha"].eq(best_model.alpha)
    search.to_csv(reports / "validation_search.csv", index=False)
    np.savez(
        run_dir / "model.npz", coef=best_model.coef_,
        intercept=best_model.intercept_, alpha=best_model.alpha,
    )
    print(f"Selected alpha={best_model.alpha:g}; no train+validation refit.", flush=True)
    del X_train, X_validation

    # Test labels are read only after the validation choice is fixed.
    predictions = []
    for dataset in EVALUATION_GROUPS:
        frame = load_responses(dataset)
        X, _ = make_fingerprint_inputs(frame, features)
        frame["prediction"] = best_model.predict(X.astype(np.float64))
        frame["dataset"] = dataset
        predictions.append(frame[
            ["dataset", "pair_id", "cell_id", "drug_id", "response", "prediction"]
        ])
        del X
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_csv(reports / "predictions.csv", index=False)
    per_drug = per_drug_metrics(predictions, train)
    summary = summarize_per_drug(per_drug)

    # Pair each drug's RMSE with the baseline on the same reporting panel.
    baseline = pd.read_csv(ROOT / "reports/drug_mean_per_drug.csv")
    baseline = baseline.loc[baseline["included_in_summary"]]
    comparisons = []
    for dataset in EVALUATION_GROUPS:
        eligible = per_drug.loc[
            per_drug["dataset"].eq(dataset) & per_drug["included_in_summary"]
        ]
        paired = eligible.merge(
            baseline.loc[baseline["dataset"].eq(dataset), ["drug_id", "rmse"]],
            on="drug_id", suffixes=("_ridge", "_drug_mean"), validate="one_to_one",
        )
        assert len(paired) == len(eligible)
        differences = (paired["rmse_ridge"] - paired["rmse_drug_mean"]).to_numpy()
        rng = np.random.default_rng(718)
        bootstrap_changes = rng.choice(
            differences, size=(5000, len(differences)), replace=True
        ).mean(axis=1)
        lower, upper = np.quantile(bootstrap_changes, [0.025, 0.975])
        comparisons.append({
            "dataset": dataset,
            "drug_mean_macro_rmse": paired["rmse_drug_mean"].mean(),
            "rmse_change_vs_drug_mean": differences.mean(),
            "rmse_change_ci_lower": lower, "rmse_change_ci_upper": upper,
        })
    summary = summary.merge(pd.DataFrame(comparisons), on="dataset", validate="one_to_one")
    per_drug.to_csv(reports / "per_drug.csv", index=False)
    summary.to_csv(reports / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
