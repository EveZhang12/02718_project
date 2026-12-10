"""Plot the completed fingerprint-MLP validation learning curves."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    reports = ROOT / "reports/mlp"
    history = pd.read_csv(reports / "validation_history.csv")
    search = pd.read_csv(reports / "validation_search.csv")
    details = pd.read_csv(reports / "seed_details.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (lr, dropout), frame in history.groupby(["learning_rate", "dropout"], sort=False):
        axes[0].plot(frame.epoch, frame.validation_rmse, label=f"LR {lr}, dropout {dropout}")
        best = search.loc[search.learning_rate.eq(lr) & search.dropout.eq(dropout)].iloc[0]
        axes[0].axvline(
            best.best_epoch, color="0.55", linewidth=0.85,
            linestyle=(0, (3, 3)), alpha=0.65, zorder=1,
        )
    axes[0].set_title("A. Parameter search (seed 718)")
    for seed in [608, 718, 828]:
        frame = pd.read_csv(reports / f"seed_{seed}/training_history.csv")
        axes[1].plot(frame.epoch, frame.validation_rmse, label=f"Seed {seed}")
        best = details.loc[details.seed.eq(seed)].iloc[0]
        axes[1].axvline(
            best.best_epoch, color="0.55", linewidth=0.85,
            linestyle=(0, (3, 3)), alpha=0.65, zorder=1,
        )
    axes[1].set_title("B. Selected configuration")
    for ax in axes:
        ax.set_xlabel("Training epoch")
        ax.set_ylabel("GDSC2 validation RMSE")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(reports / "validation_curves.png", dpi=180)
    plt.close(fig)
    print("Saved reports/mlp/validation_curves.png")


if __name__ == "__main__":
    main()
