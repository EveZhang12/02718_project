"""Plot matched response agreement, fixed-panel models, and drug-class transfer."""
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MATCH = ROOT / "reports/matched_transfer"
CLASSES = ROOT / "reports/drug_class"
BLUE = "#4C78A8"
MODELS = ["drug_mean", "ridge", "xgboost", "mlp", "gnn"]
LABELS = {"drug_mean":"Drug mean", "ridge":"Ridge", "xgboost":"XGBoost", "mlp":"MLP", "gnn":"GNN"}
ERROR_STYLE = {"ecolor":".45", "capsize":1.5, "elinewidth":.9, "capthick":.9}


def clean_axis(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.set_axisbelow(True)


def plot_matched_models():
    summary = pd.read_csv(MATCH / "stability_summary.csv").set_index("model").loc[MODELS]
    fig, ax = plt.subplots(figsize=(9,4.7))
    x, width = np.arange(len(MODELS)), .34
    for offset, screen, hatch, label in [
        (-width/2,"gdsc","","GDSC2"),(width/2,"ctrp","//","CTRPv2"),
    ]:
        ax.bar(
            x+offset,summary[f"macro_rmse_{screen}_mean"],width,
            yerr=summary[f"macro_rmse_{screen}_sd"].fillna(0),
            color=BLUE,hatch=hatch,edgecolor="white",linewidth=.7,
            error_kw=ERROR_STYLE,label=label,
        )
    ceiling = max(
        (summary[f"macro_rmse_{screen}_mean"]+summary[f"macro_rmse_{screen}_sd"].fillna(0)).max()
        for screen in ["gdsc","ctrp"]
    )
    ax.set_ylim(0,ceiling*1.12)
    ax.set_xticks(x,[LABELS[m] for m in MODELS])
    ax.set_ylabel("Macro RMSE (lower is better)")
    ax.set_title("Same 2,298 cell-drug pairs, 41 eligible drugs")
    clean_axis(ax)
    ax.legend(frameon=False,ncol=2)
    fig.text(.5,.025,"Neural/tree models: metric mean +/- seed SD (608, 718, 828). Ridge and drug mean: one fit.",ha="center",fontsize=8,color=".35")
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(MATCH/"model_comparison.png",dpi=220)
    plt.close(fig)


def plot_responses():
    pairs = pd.read_csv(MATCH/"matched_pairs.csv")
    drugs = pd.read_csv(MATCH/"response_per_drug.csv")
    drugs = drugs.loc[drugs.included_in_summary]
    fig, axes = plt.subplots(1,2,figsize=(11,4.6))
    low = min(pairs.response_gdsc.min(),pairs.response_ctrp.min())-.3
    high = max(pairs.response_gdsc.max(),pairs.response_ctrp.max())+.3
    density = axes[0].hexbin(pairs.response_gdsc,pairs.response_ctrp,gridsize=40,mincnt=1,cmap="Blues",bins="log")
    axes[0].plot([low,high],[low,high],"--",color=".5",lw=.9)
    axes[0].set(xlim=(low,high),ylim=(low,high),xlabel="GDSC2 log IC50",ylabel="CTRPv2 log IC50",title="2,850 identical measured pairs")
    axes[0].set_aspect("equal",adjustable="box")
    fig.colorbar(density,ax=axes[0],label="Number of pairs",fraction=.045,pad=.03)
    axes[1].hist(drugs.screen_spearman,bins=np.linspace(-1,1,17),color=BLUE,edgecolor="white",linewidth=.6)
    axes[1].axvline(0,color=".5",ls="--",lw=.9)
    axes[1].set(xlabel="Within-drug cross-screen Spearman",ylabel="Number of drugs",title="Cell ranking agreement: 41 eligible drugs",xlim=(-1,1))
    for ax in axes:
        clean_axis(ax)
    fig.text(.5,.02,"Response agreement uses observed labels, independently of model predictions.",ha="center",fontsize=9,color=".35")
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(MATCH/"response_agreement.png",dpi=220)
    plt.close(fig)


def plot_classes():
    summary = pd.read_csv(CLASSES/"matched_transfer_summary.csv")
    summary = summary.loc[summary.interpret_class]
    pathways = sorted(summary.pathway.unique())
    models = ["ridge","xgboost","mlp","gnn"]
    hatches = ["","//","..","xx"]
    x, width = np.arange(len(pathways)), .18
    fig, ax = plt.subplots(figsize=(12,5.1))
    for i,(model,hatch) in enumerate(zip(models,hatches)):
        frame = summary.loc[summary.model.eq(model)].set_index("pathway").loc[pathways]
        ax.bar(
            x+(i-1.5)*width,frame.macro_rmse_change_mean,width,
            yerr=frame.macro_rmse_change_sd.fillna(0),
            color=BLUE,hatch=hatch,edgecolor="white",linewidth=.7,
            error_kw=ERROR_STYLE,label=LABELS[model],
        )
    counts = summary.loc[summary.model.eq("ridge")].set_index("pathway").drugs
    ax.set_xticks(x,[fill(p,19)+f"\n(n={int(counts[p])} drugs)" for p in pathways])
    ax.set_ylabel("Macro RMSE change: CTRPv2 - GDSC2")
    ax.set_title("Drug-class transfer on identical held-out pairs")
    ax.axhline(0,color=".5",lw=.8)
    clean_axis(ax)
    ax.legend(frameon=False,ncol=4,loc="upper left")
    ax.margins(y=.20)
    fig.text(.5,.025,"Positive = higher error in CTRPv2. Gray error bars = seed SD. Classes require >=3 eligible matched drugs.",ha="center",fontsize=9,color=".35")
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(CLASSES/"matched_class_transfer.png",dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    plot_matched_models()
    plot_responses()
    plot_classes()
    print("Matched-model, response-agreement, and drug-class figures saved.")
