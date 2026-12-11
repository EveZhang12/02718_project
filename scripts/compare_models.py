"""Summarize the completed models on their common evaluation drug panels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["GDSC2_test", "CTRPv2_heldout_shared", "CTRPv2_naturally_new"]
LABELS = ["GDSC2 test", "CTRPv2 held-out shared", "CTRPv2 naturally new"]
MODELS = ["drug_mean", "ridge", "xgboost", "mlp", "gnn"]
DISPLAY = ["Drug mean", "Ridge", "XGBoost", "MLP", "GNN"]
BAR_COLOR = "#4C78A8"


def main():
    output = ROOT / "reports/model_comparison"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for model in MODELS:
        if model in ["drug_mean", "ridge"]:
            path = ROOT / ("reports/drug_mean_summary.csv" if model == "drug_mean"
                           else "reports/ridge/summary.csv")
            frame = pd.read_csv(path)
            frame["seeds"] = 1
            for metric in ["macro_rmse", "macro_spearman"]:
                frame[metric + "_mean"] = frame[metric]
                frame[metric + "_sd"] = np.nan
        else:
            frame = pd.read_csv(ROOT / f"reports/{model}/stability_summary.csv")
        frame = frame.set_index("dataset").loc[GROUPS].reset_index()
        for row in frame.itertuples(index=False):
            records.append({
                "model": model, "dataset": row.dataset, "seeds": row.seeds,
                "drugs": row.drugs, "response_pairs": row.response_pairs,
                "macro_rmse_mean": row.macro_rmse_mean, "macro_rmse_sd": row.macro_rmse_sd,
                "macro_spearman_mean": row.macro_spearman_mean,
                "macro_spearman_sd": row.macro_spearman_sd,
            })
    summary = pd.DataFrame(records)
    for dataset in GROUPS:
        group = summary.loc[summary.dataset.eq(dataset)]
        assert group.drugs.nunique() == group.response_pairs.nunique() == 1
    summary.to_csv(output / "summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, dataset, label in zip(axes, GROUPS, LABELS):
        group = summary.loc[summary.dataset.eq(dataset)].set_index("model").loc[MODELS]
        ax.bar(np.arange(5), group.macro_rmse_mean, color=BAR_COLOR, width=0.65)
        repeated = group.seeds.gt(1).to_numpy()
        ax.errorbar(np.arange(5)[repeated], group.macro_rmse_mean.to_numpy()[repeated],
                    yerr=group.macro_rmse_sd.to_numpy()[repeated], fmt="none",
                    ecolor="0.45", capsize=1.5, elinewidth=0.9, capthick=0.9)
        ax.set_xticks(np.arange(5), DISPLAY, rotation=35, ha="right")
        ax.set_title(label, fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    upper = (summary.macro_rmse_mean + summary.macro_rmse_sd.fillna(0)).max()
    axes[0].set_ylabel("Macro RMSE (lower is better)")
    axes[0].set_ylim(0, upper * 1.12)
    fig.text(
        0.5, 0.025,
        "Error bars show sample SD across seeds 608, 718, and 828. Ridge and drug mean each use one fit.",
        ha="center", fontsize=8, color="0.35",
    )
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(output / "macro_rmse_comparison.png", dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False))
    print("Error bars show sample SD across three seeds; deterministic references have no seed error bars.")


if __name__ == "__main__":
    main()
