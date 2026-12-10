"""Summarize the completed expression controls and plot their comparisons."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train_mlp import SEEDS, EVALUATION_GROUPS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/expression_controls"
CONTROLS = ["drug_only", "shuffled_expression"]
LABELS = {
    "drug_mean": "Drug mean", "full_mlp": "Full MLP",
    "drug_only": "Drug-only MLP", "shuffled_expression": "Shuffled expression",
}
GROUP_LABELS = ["GDSC2 test", "CTRPv2 held-out shared", "CTRPv2 naturally new"]
BLUE = "#4C78A8"


def summarize():
    frames = []
    baseline = pd.read_csv(ROOT / "reports/drug_mean_summary.csv")
    baseline = baseline.rename(columns={"macro_rmse": "macro_rmse_mean", "macro_spearman": "macro_spearman_mean"})
    baseline = baseline.assign(model="drug_mean", seeds=1, macro_rmse_sd=np.nan, macro_spearman_sd=np.nan)
    # Drug-mean Spearman is undefined for constant within-drug predictions.
    baseline["macro_spearman_mean"] = np.nan
    frames.append(baseline)
    for name, path in {
        "full_mlp": ROOT / "reports/mlp/stability_summary.csv",
        **{control: REPORTS / control / "stability_summary.csv" for control in CONTROLS},
    }.items():
        frames.append(pd.read_csv(path).assign(model=name))
    columns = [
        "model", "dataset", "seeds", "drugs", "response_pairs",
        "macro_rmse_mean", "macro_rmse_sd", "macro_spearman_mean", "macro_spearman_sd",
    ]
    summary = pd.concat(frames, ignore_index=True)[columns]
    summary.to_csv(REPORTS / "summary.csv", index=False)
    comparisons = pd.concat([
        pd.read_csv(REPORTS / control / "comparisons_by_seed.csv").assign(control=control)
        for control in CONTROLS
    ], ignore_index=True)
    comparisons.to_csv(REPORTS / "comparisons_by_seed.csv", index=False)
    return summary


def plot_comparison(summary):
    models = list(LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, dataset, title in zip(axes, EVALUATION_GROUPS, GROUP_LABELS):
        frame = summary.loc[summary.dataset.eq(dataset)].set_index("model").loc[models]
        ax.bar(
            np.arange(len(models)), frame.macro_rmse_mean, color=BLUE, width=0.62,
            yerr=frame.macro_rmse_sd.fillna(0),
            error_kw={"ecolor": "0.45", "capsize": 1.5, "elinewidth": 0.9, "capthick": 0.9},
        )
        ax.set_xticks(np.arange(len(models)), [LABELS[name] for name in models], rotation=24, ha="right")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, (summary.macro_rmse_mean + summary.macro_rmse_sd.fillna(0)).max() * 1.08)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Macro RMSE (lower is better)")
    fig.suptitle("Does cell-specific expression improve the fingerprint MLP?", fontsize=13)
    fig.text(.5, .02, "Neural models: mean +/- sample SD across seeds 608, 718, 828. Drug mean: one fixed baseline.", ha="center", fontsize=9, color=".35")
    fig.tight_layout(rect=(0, .06, 1, .94))
    fig.savefig(REPORTS / "macro_rmse_comparison.png", dpi=220)
    plt.close(fig)


def plot_validation():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=False)
    colors = ["#4C78A8", "#72A4BA", "#8C8C8C", "#A6A6A6"]
    for row, control in enumerate(CONTROLS):
        folder = REPORTS / control
        search = pd.read_csv(folder / "validation_search.csv")
        history = pd.read_csv(folder / "validation_history.csv")
        for color, record in zip(colors, search.itertuples(index=False)):
            candidate = history.loc[
                history.learning_rate.eq(record.learning_rate) & history.dropout.eq(record.dropout)
            ]
            label = f"lr={record.learning_rate:g}, dropout={record.dropout:g}"
            axes[row, 0].plot(candidate.epoch, candidate.validation_rmse, color=color, lw=1.2, label=label)
            axes[row, 0].axvline(record.best_epoch, color=".65", ls="--", lw=.7, alpha=.6)
        details = pd.read_csv(folder / "seed_details.csv").set_index("seed")
        for color, seed in zip(colors, SEEDS):
            candidate = pd.read_csv(folder / f"seed_{seed}/training_history.csv")
            axes[row, 1].plot(candidate.epoch, candidate.validation_rmse, color=color, lw=1.2, label=f"Seed {seed}")
            axes[row, 1].axvline(details.loc[seed, "best_epoch"], color=".65", ls="--", lw=.7, alpha=.6)
        axes[row, 0].set_title(f"{LABELS[control]}: four-candidate search (718)", fontsize=10)
        axes[row, 1].set_title(f"{LABELS[control]}: selected settings, three seeds", fontsize=10)
        for ax in axes[row]:
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Validation RMSE")
            ax.grid(axis="y", alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Expression-control validation curves", fontsize=13)
    fig.text(.5, .01, "Thin gray dashed lines mark best validation epochs; best weights are restored.", ha="center", fontsize=9, color=".35")
    fig.tight_layout(rect=(0, .03, 1, .96))
    fig.savefig(REPORTS / "validation_curves.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    plot_comparison(summarize())
    plot_validation()
    print("Expression-control summary, paired comparisons, and figures saved.")
