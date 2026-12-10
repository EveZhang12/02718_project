"""Explore the shared GDSC2 and CTRPv2 data and save a summary and histogram."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = {
    "GDSC2_train": "GDSC2_train.csv",
    "GDSC2_validation": "GDSC2_validation.csv",
    "GDSC2_test": "GDSC2_test.csv",
    "CTRPv2_heldout_shared": "CTRPv2_heldout_shared_cells.csv",
    "CTRPv2_naturally_new": "CTRPv2_naturally_new_cells.csv",
    "CTRPv2_training_seen": "CTRPv2_training_seen_cells.csv",
    "CTRPv2_validation_seen": "CTRPv2_validation_seen_cells.csv",
    "CTRPv2_QC_excluded": "CTRPv2_QC_excluded_GDSC_cells.csv",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/shared_data_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = {
        name: pd.read_csv(args.data_dir / filename, low_memory=False)
        for name, filename in DATA_FILES.items()
    }
    records = []
    for name, frame in frames.items():
        records.append({
            "dataset": name,
            "cell_lines": frame["cell_id"].nunique(),
            "drugs": frame["drug_id"].nunique(),
            "response_pairs": len(frame),
            "missing_response": frame["response"].isna().sum(),
            "nonfinite_response": (~np.isfinite(frame["response"])).sum(),
            "duplicate_pairs": frame.duplicated(["cell_id", "drug_id"]).sum(),
            "response_min": frame["response"].min(),
            "response_q25": frame["response"].quantile(0.25),
            "response_median": frame["response"].median(),
            "response_q75": frame["response"].quantile(0.75),
            "response_max": frame["response"].max(),
        })
    summary = pd.DataFrame(records)
    summary.to_csv(args.output_dir / "data_summary.csv", index=False)
    print("\nDataset sizes")
    print(summary[["dataset", "cell_lines", "drugs", "response_pairs"]].to_string(index=False))
    print("\nMissing responses, nonfinite responses, and duplicate cell-drug pairs")
    print(summary[["dataset", "missing_response", "nonfinite_response", "duplicate_pairs"]].to_string(index=False))

    train = frames["GDSC2_train"]
    print("\nExample training records")
    print(train[["cell_id", "drug_id", "response", "cell_index", "drug_index"]].head(3).to_string(index=False))

    with np.load(args.data_dir / "expression_features.npz", allow_pickle=False) as expression:
        print("\nExpression matrix (cells, genes):", expression["X"].shape)
    with np.load(args.data_dir / "drug_fingerprints.npz", allow_pickle=False) as fingerprints:
        print("Fingerprint matrix (drugs, bits):", fingerprints["X"].shape)
    with np.load(args.data_dir / "drug_graphs.npz", allow_pickle=False) as graphs:
        print("Atom feature matrix (all atoms, features):", graphs["atom_features"].shape)
        print("Bond feature matrix (directed edges, features):", graphs["edge_features"].shape)

    split_cells = {
        split: set(frames["GDSC2_" + split]["cell_id"])
        for split in ["train", "validation", "test"]
    }
    print("\nCell overlap between GDSC2 splits")
    for first, second in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        overlap = len(split_cells[first] & split_cells[second])
        print(f"{first} / {second}: {overlap}")
        assert overlap == 0, f"Cell overlap between {first} and {second}"

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(train["response"], bins=40, color="steelblue", edgecolor="white")
    ax.set(
        xlabel="Drug response: ln(IC50 / 1 micromolar)",
        ylabel="Cell-drug pairs",
        title="GDSC2 training response distribution",
    )
    fig.tight_layout()
    fig.savefig(args.output_dir / "train_response_distribution.png", dpi=150)
    plt.close(fig)
    print("\nSaved reports: data_summary.csv and train_response_distribution.png")


if __name__ == "__main__":
    main()
