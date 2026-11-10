"""Export English Model 2 figures and tables without fitting or modifying a model.

Read saved tables with --results-dir, or a completed English-format training run
with --run-dir. Use a new output directory to protect existing experiments.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "compmed_model2_matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False,
                     "svg.fonttype": "path", "font.size": 10, "savefig.facecolor": "white"})
COLORS = ["#227C9D", "#D58A3A"]
TABLES = ["metrics_summary.csv", "training_history.csv", "per_drug_results_with_confidence_intervals.csv"]


def save(fig, output, name):
    for extension in ["png", "svg"]:
        fig.savefig(output / f"{name}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_figures(output, history, metrics, panel, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), layout="constrained")
    axes[0].plot(history.epoch, history.train_batch_mse, label="Training minibatch MSE (dropout on)", color=COLORS[0])
    axes[0].plot(history.epoch, history.validation_rmse**2, label="Validation MSE (dropout off)", color=COLORS[1])
    axes[0].set(title="Training and validation curves", xlabel="Epoch", ylabel="Mean squared error (MSE)")
    axes[0].legend(fontsize=8)
    axes[1].plot(history.epoch, history.validation_rmse, color=COLORS[0])
    axes[1].axvline(summary["selected_epoch"], color=COLORS[1], linestyle="--",
                    label=f"Selected epoch: {summary['selected_epoch']}")
    axes[1].set(title=f"{summary['epochs_completed']} epochs; selected using validation only",
                xlabel="Epoch", ylabel="Validation RMSE (lower is better)")
    axes[1].legend(fontsize=9)
    for ax in axes: ax.grid(alpha=.2)
    save(fig, output, "figure1_training_curves")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), layout="constrained")
    axes[0].scatter(panel.baseline_rmse, panel.model_rmse, color=COLORS[0], s=22, alpha=.7)
    bound = panel[["baseline_rmse", "model_rmse"]].max().max() * 1.05
    axes[0].plot([0, bound], [0, bound], "--", color="gray", label="Equal error")
    axes[0].set(xlabel="Training drug-mean baseline RMSE", ylabel="Model 2 RMSE",
                title="One point per drug; below the line favors Model 2")
    axes[0].legend(fontsize=8)
    axes[1].hist(panel.model_spearman.dropna(), bins=18, color=COLORS[0], edgecolor="white")
    axes[1].set(xlabel="Per-drug Spearman rank correlation", ylabel="Number of drugs",
                title=f"Cell-sensitivity ordering: fixed {len(panel)}-drug panel")
    for ax in axes: ax.grid(alpha=.15)
    save(fig, output, "figure2_per_drug_test_results")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    x = np.arange(3)
    for i, (method, label) in enumerate([("Model 2 fingerprint MLP", "Model 2"),
                                        ("Training drug-mean baseline", "Drug-mean baseline")]):
        pooled = metrics.loc[metrics.aggregation.eq("pooled") & metrics.model.eq(method)].set_index("dataset")
        for ax, key in zip(axes[:2], ["rmse", "spearman"]):
            bars = ax.bar(x + (i-.5)*.36, pooled.loc[["training", "validation", "test"], key],
                          width=.36, label=label, color=COLORS[i])
            ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    for ax in axes[:2]:
        ax.set_xticks(x, ["Training", "Validation", "Test"])
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(axis="y", alpha=.2)
    axes[0].set(title="Pooled records: prediction error", ylabel="RMSE (lower is better)", ylim=(0, 1.48))
    axes[1].set(title="Pooled records: rank correlation", ylabel="Spearman (higher is better)", ylim=(0, 1.05))
    macro = metrics.loc[metrics.aggregation.eq("fixed_panel_per_drug_macro_average")].set_index("model")
    values = macro.loc[["Model 2 fingerprint MLP", "Training drug-mean baseline"], "rmse"].to_numpy()
    boot = summary.get("paired_cell_bootstrap")
    options = {}
    if boot is not None:
        intervals = [boot["model_macro_rmse_ci95"], boot["baseline_macro_rmse_ci95"]]
        options = {"yerr": np.array([[v-ci[0] for v, ci in zip(values, intervals)],
                                      [ci[1]-v for v, ci in zip(values, intervals)]]), "capsize": 5}
    axes[2].bar([0, 1], values, color=COLORS, **options)
    for i, value in enumerate(values):
        y = intervals[i][1] if boot is not None else value
        axes[2].text(i, y+.025, f"{value:.4f}", ha="center", fontsize=9)
    axes[2].set_xticks([0, 1], ["Model 2", "Drug-mean\nbaseline"])
    axes[2].set(title=f"Test: equal-weight mean over {len(panel)} drugs", ylabel="Per-drug macro RMSE (lower is better)", ylim=(0, 1.48))
    axes[2].grid(axis="y", alpha=.2)
    note = "Right: error bars are paired cell-line bootstrap 95% confidence intervals." if boot is not None else "No macro intervals supplied; none are inferred from per-drug intervals."
    fig.supxlabel(note + " Pooled and per-drug metrics use different aggregation.", fontsize=9)
    save(fig, output, "figure3_key_metrics")


def draw_architecture(output, summary):
    c = summary["model_config"]
    fig, ax = plt.subplots(figsize=(16, 10.5))
    ax.set(xlim=(0, 20), ylim=(0, 13)); ax.axis("off")
    blue, teal, orange = "#227C9D", "#167D82", "#B86113"

    def box(x, y, w, h, title, body, color=blue):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.03,rounding_size=.13",
                                    edgecolor=color, facecolor="#F3F7FA", linewidth=1.6))
        ax.text(x+w/2, y+h-.25, title, ha="center", va="top", fontsize=13, fontweight="bold", color=color)
        ax.text(x+w/2, y+(h-.5)/2, body, ha="center", va="center", fontsize=10.5, linespacing=1.6, color="#183044")

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17, color="#5A6B7B", linewidth=1.6))

    ax.text(.3, 12.6, "Model 2 | Molecular-fingerprint MLP + expression encoder", fontsize=22, color="#183044", weight="bold")
    ax.text(.3, 12, "Predict the sensitivity of one cell line to one drug using two complementary inputs.", fontsize=12, color="#5A6B7B")
    for y, name, dim, detail, title in [
        (8.7, "Cell expression", c["expression_dim"], "standardized\ngene values", "Expression encoder"),
        (5.3, "Drug fingerprint", c["fingerprint_dim"], "binary bits", "Fingerprint MLP"),
    ]:
        box(.3, y, 3.1, 1.6, name, f"{dim:,} {detail}\n[B, {dim}]")
        box(4.1, y-.4, 6.5, 2.4, title,
            f"Linear: {dim} → {c['encoder_hidden']}\nReLU → Dropout (p = {c['dropout']})\n"
            f"Linear: {c['encoder_hidden']} → {c['embedding_dim']} → ReLU", teal)
        box(11.3, y, 2.9, 1.6, "Cell embedding" if y > 7 else "Drug embedding",
            f"{c['embedding_dim']} features\n[B, {c['embedding_dim']}]", teal)
        arrow((3.4, y+.8), (4.1, y+.8)); arrow((10.6, y+.8), (11.3, y+.8))
    combined = 2*c["embedding_dim"]
    box(15.2, 7.6, 4.4, 1.7, "Concatenate", f"128 + 128 = {combined} features\n[B, {combined}]", orange)
    arrow((14.2, 9.5), (15.2, 8.8)); arrow((14.2, 6.1), (15.2, 8))
    box(15.2, 4, 4.4, 2.6, "Prediction head", f"Linear: {combined} → {c['head_hidden']}\n"
        f"ReLU → Dropout (p = {c['dropout']})\nLinear: {c['head_hidden']} → 1", orange)
    arrow((17.4, 7.6), (17.4, 6.6))
    box(15.2, 1.2, 4.4, 1.8, "Continuous output", "ln(IC50 / 1 µM)\nLower = greater sensitivity\nUnrestricted output range", orange)
    arrow((17.4, 4), (17.4, 3))
    box(.3, 1.2, 13.9, 2.8, "Training and inference", "MSE compares predictions with experimental responses; AdamW updates all three modules.\n"
        f"B = records per minibatch (128 in the formal run); {summary['parameters']:,} trainable parameters.\n"
        f"Completed {summary['epochs_completed']} epochs; selected epoch {summary['selected_epoch']} by validation RMSE only.\n"
        "Inference needs expression and fingerprints, without response labels.")
    ax.text(.3, .6, "Linear: learned affine transform. ReLU: nonlinear activation. Dropout: random masking during training; off at inference.", fontsize=10, color="#5A6B7B")
    ax.text(.3, .15, "Layer widths and dropout are implementation choices; the proposal specifies the model family, not these numerical settings.", fontsize=10, color="#5A6B7B")
    save(fig, output, "model2_current_architecture")


def export(results_dir, output):
    if output.exists():
        raise FileExistsError("Output exists. Choose a new directory to preserve saved results.")
    summary = json.loads((results_dir / "experiment_summary.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    for name in [*TABLES, "experiment_summary.json", "README.md"]:
        if (results_dir / name).exists(): shutil.copy2(results_dir / name, output / name)
    draw_figures(output, pd.read_csv(results_dir / "training_history.csv"),
                 pd.read_csv(results_dir / "metrics_summary.csv"),
                 pd.read_csv(results_dir / "per_drug_results_with_confidence_intervals.csv"), summary)
    draw_architecture(output, summary)
    print(f"Exported English figures and unchanged numerical tables to {output}")


def export_run(run, output):
    """Adapt a completed English-format run to the portable results schema."""
    training = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    evaluation = json.loads((run / "evaluation/evaluation_results.json").read_text(encoding="utf-8"))
    if training["smoke_test_only"]:
        raise ValueError("A smoke-test run cannot be presented as formal performance.")
    with tempfile.TemporaryDirectory(prefix="compmed_model2_results_") as temporary:
        source = Path(temporary)
        for original, exported in [("metrics_summary.csv", "metrics_summary.csv"),
            ("fixed_panel_per_drug_results_with_confidence_intervals.csv", "per_drug_results_with_confidence_intervals.csv")]:
            shutil.copy2(run / "evaluation" / original, source / exported)
        pd.DataFrame([{"epoch": r["epoch"], "train_batch_mse": r["train_mse"],
                       "validation_rmse": r["validation"]["rmse"], "validation_spearman": r["validation"]["spearman"]}
                      for r in training["history"]]).to_csv(source / "training_history.csv", index=False, encoding="utf-8-sig")
        summary = {key: training[key] for key in ["model_config", "parameters", "epochs_completed", "selected_epoch"]}
        summary["paired_cell_bootstrap"] = evaluation["paired_cell_bootstrap"]
        summary["training_config"] = training["train_config"]
        (source / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        export(source, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--results-dir", type=Path, help="Saved English result tables and experiment summary")
    source.add_argument("--run-dir", type=Path, help="Completed English-format full run with evaluation output")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the result export")
    args = parser.parse_args()
    if args.run_dir:
        export_run(args.run_dir.resolve(), args.output_dir.resolve())
    else:
        export((args.results_dir or ROOT / "results").resolve(), args.output_dir.resolve())
