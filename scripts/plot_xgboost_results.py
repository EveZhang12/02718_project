"""Plot validation curves from the completed three-seed XGBoost experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    reports = ROOT / "reports/xgboost"
    history = pd.read_csv(reports / "validation_history.csv")
    search = pd.read_csv(reports / "validation_search.csv")
    details = pd.read_csv(reports / "seed_details.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (depth, child), frame in history.groupby(["max_depth", "min_child_weight"]):
        line, = axes[0].plot(frame["round"], frame["validation_rmse"], label=f"Depth {depth}, child {child}")
        best = search.loc[search.max_depth.eq(depth) & search.min_child_weight.eq(child)].iloc[0]
        axes[0].scatter(best.best_rounds, frame.loc[frame['round'].eq(best.best_rounds), 'validation_rmse'], color=line.get_color(), s=24)
    axes[0].axvline(1000, color="gray", linestyle="--", linewidth=1, label="Initial round limit")
    axes[0].set_title("A. Parameter search (seed 718)")
    for seed in [608, 718, 828]:
        frame = pd.read_csv(reports / f"seed_{seed}/validation_history.csv")
        # A late-round view makes small differences between seeds visible.
        shown = frame.loc[frame["round"] >= 500]
        line, = axes[1].plot(shown["round"], shown["validation_rmse"], label=f"Seed {seed}")
        best = details.loc[details.seed.eq(seed)].iloc[0]
        axes[1].scatter(best.best_rounds, frame.loc[frame['round'].eq(best.best_rounds), 'validation_rmse'], color=line.get_color(), s=24)
    axes[1].set_title("B. Selected configuration (round 500 onward)")
    for ax in axes:
        ax.set_xlabel("Boosting round")
        ax.set_ylabel("GDSC2 validation RMSE")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(reports / "validation_curves.png", dpi=180)
    plt.close(fig)
    print("Saved reports/xgboost/validation_curves.png")


if __name__ == "__main__":
    main()
