"""Shared per-drug metrics for the baseline and prediction models."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def per_drug_metrics(predictions, train):
    """Score all drugs and mark the count-based reporting panel."""
    train_counts = train.groupby("drug_id")["cell_id"].nunique()
    records = []
    for dataset, frame in predictions.groupby("dataset", sort=False):
        for drug_id, group in frame.groupby("drug_id"):
            n_train = int(train_counts.loc[drug_id])
            n_eval = group["cell_id"].nunique()
            observed = group["response"].to_numpy()
            predicted = group["prediction"].to_numpy()
            correlation = np.nan
            if np.ptp(observed) > 0 and np.ptp(predicted) > 0:
                correlation = spearmanr(observed, predicted).statistic
            records.append({
                "dataset": dataset,
                "drug_id": drug_id,
                "n_train_cells": n_train,
                "n_eval_cells": n_eval,
                "response_pairs": len(group),
                "rmse": np.sqrt(np.mean((observed - predicted) ** 2)),
                "spearman": correlation,
                "included_in_summary": n_train >= 50 and n_eval >= 30,
            })
    return pd.DataFrame(records)


def summarize_per_drug(per_drug):
    """Average eligible drugs equally and bootstrap their mean RMSE."""
    records = []
    for dataset in per_drug["dataset"].unique():
        eligible = per_drug.loc[
            per_drug["dataset"].eq(dataset) & per_drug["included_in_summary"]
        ]
        values = eligible["rmse"].to_numpy()
        rng = np.random.default_rng(718)
        bootstrap_means = rng.choice(
            values, size=(5000, len(values)), replace=True
        ).mean(axis=1)
        lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
        records.append({
            "dataset": dataset,
            "drugs": len(eligible),
            "response_pairs": eligible["response_pairs"].sum(),
            "macro_rmse": values.mean(),
            "macro_rmse_ci_lower": lower,
            "macro_rmse_ci_upper": upper,
            "macro_spearman": eligible["spearman"].mean(),
        })
    return pd.DataFrame(records)
