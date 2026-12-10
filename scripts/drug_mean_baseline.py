"""Fit the training-only drug-mean baseline and evaluate the three test groups."""
from pathlib import Path

import pandas as pd

from data_utils import load_responses
from evaluation import per_drug_metrics, summarize_per_drug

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
    per_drug = per_drug_metrics(pd.concat(predictions, ignore_index=True), train)
    summary = summarize_per_drug(per_drug)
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
