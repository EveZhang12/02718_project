"""Draw the report figures from saved V3 results. No training or scoring is run.

From a checkout: python scripts/plot_report_figures.py --out report_figures
From the review package: python plot_report_figures.py --repo PATH_TO_CHECKOUT
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd


# Same order, color and hatch as compare_models.py and plot_transfer_results.py.
BLUE = "#4C78A8"
MODELS = ["drug_mean", "ridge", "xgboost", "mlp", "gnn"]
NAMES = ["Drug mean", "Ridge", "XGBoost", "MLP", "GNN"]
COHORTS = {
    "GDSC2_test": "GDSC2 test",
    "CTRPv2_heldout_shared": "CTRPv2 held-out shared",
    "CTRPv2_naturally_new": "CTRPv2 naturally new",
}
WIDTH = 7.08  # inches, about 180 mm
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.labelpad": 2.0,
    "axes.unicode_minus": True,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "hatch.linewidth": 0.75,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "02718",
    "savefig.facecolor": "white",
}


def export(fig, folder, name):
    """Keep the same physical dimensions and margins for all three formats."""
    for ext, meta in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}),
                      ("png", {})]:
        fig.savefig(folder / f"{name}.{ext}", dpi=600, metadata=meta)
    plt.close(fig)


def heading(fig, left, y, letter, title):
    fig.text(left, y, letter, va="center", fontsize=10.5, fontweight="bold")
    fig.text(left + .033, y, title, va="center", fontsize=9.2)


def model_diagram(reports):
    """Use the layer dimensions recorded for the selected MLP and GNN."""
    def config(name):
        path = reports / name / "selected_config.json"
        return json.loads(path.read_text(encoding="utf-8"))

    mlp, gnn = config("mlp"), config("gnn")
    expr = mlp["expression_encoder"]
    fp, graph = mlp["drug_encoder"], gnn["drug_encoder"]
    head = mlp["prediction_head"]
    if expr != gnn["expression_encoder"] or head != gnn["prediction_head"]:
        raise ValueError("The models no longer have the same expression and head dimensions.")
    if not (graph["pooling"] == "mean" and fp[-1] == graph["embedding_width"]
            and head[0] == expr[-1] + fp[-1] and head[-1] == 1):
        raise ValueError("Check the pooling, drug encoder and prediction head dimensions.")

    # Two separate models. Each branch has its own learned parameters.
    fig = plt.figure(figsize=(WIDTH, 1.88))
    for i, (letter, title) in enumerate([("A", "Fingerprint MLP"), ("B", "Molecular GNN")]):
        x0 = .006 + i * .507
        heading(fig, x0, .938, letter, title)
        ax = fig.add_axes([x0, .007, .478, .85])
        ax.set(xlim=(0, 242), ylim=(0, 115))
        ax.axis("off")

        def arrow(x, y, x2, y2):
            ax.annotate("", (x2, y2), (x, y),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=.7,
                                        shrinkA=0, shrinkB=.6, mutation_scale=8))

        def box(x, cy, width, height, label):
            ax.add_patch(Rectangle((x - width/2, cy - height/2), width, height,
                                   facecolor="white", edgecolor="black", linewidth=.65))
            ax.text(x, cy, label, ha="center", va="center", fontsize=8.1, linespacing=1.15)

        cell = f"Expression ({expr[0]:,} genes)"
        drug = f"Fingerprint ({fp[0]:,} bits)" if i == 0 else "Molecular graph"
        enc = (f"Fully connected layers\n{fp[1]} and {fp[2]} units" if i == 0 else
               f"{graph['message_layers']} message passing layers\nMean pool, project to {graph['embedding_width']}")
        for x, w, inp, label in [(51, 100, cell, f"Fully connected layers\n{expr[1]} and {expr[2]} units"),
                                 (175, 131, drug, enc)]:
            ax.text(x, 109, inp, ha="center", va="center", fontsize=8.2)
            arrow(x, 102, x, 92)
            box(x, 78, w, 28, label)
        ax.plot([51, 51, 175, 175], [64, 56, 56, 64], color="black", lw=.7)
        arrow(113, 56, 113, 47)
        box(113, 34, 175, 26, f"Concatenate ({head[0]} features)\n{head[1]} hidden units, {head[2]} output")
        arrow(113, 21, 113, 11)
        ax.text(113, 5, r"Predicted log IC$_{50}$", ha="center", va="center")
    return fig


def matched_data(reports):
    """Apply the repository's existing scoring flag to all three panels."""
    folder = reports / "matched_transfer"
    pairs = pd.read_csv(folder / "matched_pairs.csv")
    drugs = pd.read_csv(folder / "response_per_drug.csv")
    scores = pd.read_csv(folder / "stability_summary.csv").set_index("model").loc[MODELS]
    pairs = pairs.loc[pairs.included_in_summary]
    drugs = drugs.loc[drugs.included_in_summary].set_index("drug_id")
    counts = pairs.groupby("drug_id").cell_id.nunique()
    if (pairs.duplicated(["cell_id", "drug_id"]).any()
            or not counts.sort_index().equals(drugs.n_matched_cells.sort_index())
            or not scores.drugs.eq(len(drugs)).all()
            or not scores.response_pairs.eq(len(pairs)).all()
            or not scores.cells.eq(pairs.cell_id.nunique()).all()
            or not np.isfinite(drugs.screen_spearman).all()):
        raise ValueError("The matched responses, drugs and model summaries do not agree.")
    if not np.allclose(scores["macro_rmse_ctrp_mean"] - scores["macro_rmse_gdsc_mean"],
                       scores["macro_rmse_change_mean"]):
        raise ValueError("Matched model differences do not agree with the two screen means.")
    print(f"Matched panel: {len(pairs):,} pairs, {pairs.cell_id.nunique()} cell lines, "
          f"{len(drugs)} drugs. Mean observed Spearman = {drugs.screen_spearman.mean():.3f}")
    return pairs, drugs, scores


def matched_figure(reports):
    """Combine plot_responses and plot_matched_models from plot_transfer_results.py."""
    pairs, drugs, scores = matched_data(reports)
    height_inches = 2.38
    fig = plt.figure(figsize=(WIDTH, height_inches))
    heading(fig, .003, .952, "A", "Observed responses")
    heading(fig, .358, .952, "B", "Rank agreement")
    heading(fig, .645, .952, "C", "Prediction error")
    bottom, height = .252, .593

    # A. Responses from the same pair, common limits, log-scaled counts.
    ax = fig.add_axes([.061, bottom, height * height_inches / WIDTH, height])
    blues = ListedColormap(plt.get_cmap("Blues")(np.linspace(.18, 1, 256)))
    density = ax.hexbin(pairs.response_gdsc, pairs.response_ctrp, gridsize=40,
                        mincnt=1, cmap=blues, bins="log", linewidths=.12)
    if int(density.get_array().sum()) != len(pairs):
        raise ValueError("Hexagon counts do not cover all matched pairs.")
    data = pairs[["response_gdsc", "response_ctrp"]].to_numpy()
    limits = (np.floor(data.min() - .3), np.ceil(data.max() + .3))
    ax.plot(limits, limits, ls="--", lw=.8, color=".25")
    ticks = np.arange(-8, 9, 4)
    ax.set(xticks=ticks, yticks=ticks, xlim=limits, ylim=limits,
           xlabel=r"GDSC2 log IC$_{50}$", ylabel=r"CTRPv2 log IC$_{50}$")
    ax.set_aspect("equal", adjustable="box")
    cax = fig.add_axes([.282, bottom, .013, height * .88])
    bar = fig.colorbar(density, cax=cax)
    bar.ax.set_title("Pairs", fontsize=7.8, pad=4)
    cticks = [n for n in (1, 2, 5, 10, 20, 50, 100) if n <= density.norm.vmax]
    bar.set_ticks(cticks, labels=[str(t) for t in cticks])
    bar.ax.yaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(labelsize=7.5, length=2)
    bar.outline.set_linewidth(.45)

    # B. Same bin edges as the analysis figure. One correlation per eligible drug.
    ax = fig.add_axes([.415, bottom, .198, height])
    counts, _, _ = ax.hist(drugs.screen_spearman, bins=np.linspace(-1, 1, 17),
                           color=BLUE, edgecolor="white", linewidth=.55)
    if counts.sum() != len(drugs):
        raise ValueError("Spearman histogram count differs from the eligible drug count.")
    ax.axvline(0, ls="--", lw=.7, color=".35")
    ax.set(xticks=[-1, -.5, 0, .5, 1], xticklabels=["−1", "−0.5", "0", "0.5", "1"],
           xlim=(-1, 1), yticks=range(0, 16, 3), ylim=(0, 15),
           xlabel="Within-drug Spearman ρ", ylabel="Number of drugs")
    ax.grid(axis="y", lw=.45, color=".9")

    # C. Same mean bars and sample SDs as the original matched model plot.
    ax = fig.add_axes([.706, bottom, .285, height])
    x, width = np.arange(len(MODELS)), .37
    for offset, key, label, hatch in [
        (-width/2, "gdsc", "GDSC2", ""), (width/2, "ctrp", "CTRPv2", "//")
    ]:
        means = scores[f"macro_rmse_{key}_mean"].to_numpy()
        sd = scores[f"macro_rmse_{key}_sd"].to_numpy()
        ax.bar(x + offset, means, width=width, color=BLUE, edgecolor="white",
               linewidth=.4, hatch=hatch, label=label)
        keep = scores.fits.gt(1).to_numpy()
        ax.errorbar(x[keep]+offset, means[keep], yerr=sd[keep], fmt="none",
                    ecolor=".2", capsize=1.5, capthick=.7, elinewidth=.7)
    ax.set(ylim=(0, 2.22), yticks=np.arange(0, 2.1, .5), ylabel="Macro RMSE",
           xlim=(-.5, len(x)-.5))
    ax.set_xticks(x, NAMES, rotation=33, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=4)
    ax.grid(axis="y", lw=.45, color=".9")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.025),
              handlelength=1.35, columnspacing=1.1, handletextpad=.4, borderpad=.1)
    return fig


def cohort_figure(reports):
    """Combine the RMSE panels from compare_models.py and plot_expression_controls.py."""
    models = pd.read_csv(reports / "model_comparison" / "summary.csv")
    controls = pd.read_csv(reports / "expression_controls" / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.54), sharey=True, sharex=True)
    fig.subplots_adjust(left=.179, right=.985, bottom=.198, top=.823, wspace=.12)
    y = np.array([0, 1, 2, 3, 4, 5.45, 6.45])
    names = NAMES[:3] + ["Fingerprint MLP", "Molecular GNN", "Drug-only MLP", "Shuffled MLP"]
    for i, (ax, (dataset, label)) in enumerate(zip(axes, COHORTS.items())):
        base = models.loc[models.dataset.eq(dataset)].set_index("model").loc[MODELS]
        ctrl = controls.loc[controls.dataset.eq(dataset)].set_index("model")
        for original, duplicate in [("mlp", "full_mlp"), ("drug_mean", "drug_mean")]:
            if not np.isclose(base.loc[original, "macro_rmse_mean"],
                              ctrl.loc[duplicate, "macro_rmse_mean"]):
                raise ValueError(f"Shared model scores differ for {dataset}.")
        # Show the two references once. Retain the original, independently fitted controls.
        rows = pd.concat([base, ctrl.loc[["drug_only", "shuffled_expression"]]])
        if rows.drugs.nunique() != 1 or rows.response_pairs.nunique() != 1:
            raise ValueError(f"Unmatched evaluation panels in {dataset}.")
        print(f"{label}: {rows.drugs.iloc[0]} drugs, {rows.response_pairs.iloc[0]:,} pairs")
        values, sd = rows.macro_rmse_mean.to_numpy(), rows.macro_rmse_sd.to_numpy()
        repeated = rows.seeds.gt(1).to_numpy()
        ax.barh(y, values, height=.64, color=BLUE)
        ax.errorbar(values[repeated], y[repeated], xerr=sd[repeated], fmt="none",
                    ecolor=".2", capsize=1.8, elinewidth=.7, capthick=.7)
        ax.axhline(4.725, lw=.5, color=".67")
        ax.set(xlim=(0, 2.05), ylim=(7.02, -.55), yticks=y, yticklabels=names,
               xticks=np.arange(0, 2.1, .5), xlabel="Macro RMSE")
        ax.tick_params(axis="y", length=0, pad=4)
        ax.grid(axis="x", lw=.45, color=".9")
        ax.text(.5, 1.065, label + f"\n({rows.drugs.iloc[0]} drugs)", transform=ax.transAxes,
                fontsize=8.4, ha="center", va="bottom")
        ax.text(-.045, 1.155, "ABC"[i], transform=ax.transAxes, fontsize=10.5,
                fontweight="bold", ha="right", va="bottom")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root containing reports/ (defaults to the parent of scripts/).")
    parser.add_argument("--out", type=Path, default=Path("report_figures"))
    args = parser.parse_args()
    reports = args.repo.resolve() / "reports"
    if not (reports / "matched_transfer").is_dir():
        parser.error("Pass --repo with the project directory containing reports/.")
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        export(model_diagram(reports), args.out, "Figure_1_models")
        export(matched_figure(reports), args.out, "Figure_2_matched")
        export(cohort_figure(reports), args.out, "Figure_S1_cohorts")


if __name__ == "__main__":
    main()