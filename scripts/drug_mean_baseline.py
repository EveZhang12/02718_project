"""Fit the training-only drug-mean baseline and evaluate the three test groups."""
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import load_responses

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_GROUPS = [
    "GDSC2_test",
    "CTRPv2_heldout_shared",
    "CTRPv2_naturally_new",
]


def main():
    train = load_responses("GDSC2_train")
    drug_means = train.groupby("drug_id").agg(
        mean_response=("response", "mean"),
        n_train_cells=("cell_id", "nunique"),
    )
    per_drug_records = []
    predictions = []

    for dataset in EVALUATION_GROUPS:
        frame = load_responses(dataset)
        frame["prediction"] = frame["drug_id"].map(drug_means["mean_response"])
        frame["dataset"] = dataset
        # Every evaluated drug must have training responses.
        assert frame["prediction"].notna().all()
        predictions.append(frame[
            ["dataset", "pair_id", "cell_id", "drug_id", "response", "prediction"]
        ])
        for drug_id, group in frame.groupby("drug_id"):
            n_train = int(drug_means.loc[drug_id, "n_train_cells"])
            n_eval = group["cell_id"].nunique()
            rmse = np.sqrt(np.mean(
                (group["response"].to_numpy() - group["prediction"].to_numpy()) ** 2
            ))
            per_drug_records.append({
                "dataset": dataset,
                "drug_id": drug_id,
                "n_train_cells": n_train,
                "n_eval_cells": n_eval,
                "response_pairs": len(group),
                "rmse": rmse,
                # Predictions are constant within each drug, so rank correlation is undefined.
                "spearman": np.nan,
                "included_in_summary": n_train >= 50 and n_eval >= 30,
            })

    per_drug = pd.DataFrame(per_drug_records)
    summaries = []
    for dataset in EVALUATION_GROUPS:
        eligible = per_drug.loc[
            per_drug["dataset"].eq(dataset) & per_drug["included_in_summary"]
        ]
        rmse_values = eligible["rmse"].to_numpy()
        # Resample drugs to describe uncertainty in the equally weighted mean RMSE.
        rng = np.random.default_rng(718)
        bootstrap_means = rng.choice(
            rmse_values, size=(5000, len(rmse_values)), replace=True
        ).mean(axis=1)
        lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
        summaries.append({
            "dataset": dataset,
            "drugs": len(eligible),
            "response_pairs": eligible["response_pairs"].sum(),
            "macro_rmse": rmse_values.mean(),
            "macro_rmse_ci_lower": lower,
            "macro_rmse_ci_upper": upper,
            "macro_spearman": np.nan,
        })

    summary = pd.DataFrame(summaries)
    reports = ROOT / "reports"
    detail_dir = reports / "drug_mean"
    reports.mkdir(exist_ok=True)
    detail_dir.mkdir(exist_ok=True)
    per_drug.to_csv(reports / "drug_mean_per_drug.csv", index=False)
    summary.to_csv(reports / "drug_mean_summary.csv", index=False)
    drug_means.to_csv(detail_dir / "training_means.csv")
    pd.concat(predictions, ignore_index=True).to_csv(
        detail_dir / "predictions.csv", index=False
    )
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("Macro RMSE: mean of per-drug RMSE values; lower is better.")
    print("95% intervals: 5,000 bootstrap samples of drugs, seed 718.")
    print("Within-drug Spearman correlation is undefined for constant predictions.")
    print("Reports saved to reports/; training means and predictions saved to reports/drug_mean/.")


if __name__ == "__main__":
    main()
