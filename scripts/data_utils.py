"""Read the frozen response tables and model features."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data/shared_data_v1"
RESPONSE_FILES = {
    "GDSC2_train": "GDSC2_train.csv",
    "GDSC2_validation": "GDSC2_validation.csv",
    "GDSC2_test": "GDSC2_test.csv",
    "CTRPv2_heldout_shared": "CTRPv2_heldout_shared_cells.csv",
    "CTRPv2_naturally_new": "CTRPv2_naturally_new_cells.csv",
}


def load_features(data_dir=DATA_DIR):
    """Load the shared arrays once; responses refer to their row indices."""
    data_dir = Path(data_dir)
    with np.load(data_dir / "expression_features.npz", allow_pickle=False) as data:
        features = {"expression": data["X"], "cell_ids": data["cell_ids"]}
    with np.load(data_dir / "drug_fingerprints.npz", allow_pickle=False) as data:
        features["fingerprints"] = data["X"]
        features["drug_ids"] = data["drug_ids"]
    with np.load(data_dir / "drug_graphs.npz", allow_pickle=False) as data:
        features["graphs"] = {key: data[key] for key in data.files}
    return features


def load_responses(dataset, data_dir=DATA_DIR):
    """Read one fixed split without changing its rows or targets."""
    return pd.read_csv(Path(data_dir) / RESPONSE_FILES[dataset], low_memory=False)


def make_fingerprint_inputs(responses, features):
    """Combine expression and fingerprint features in response-row order."""
    cell_indices = responses["cell_index"].to_numpy()
    drug_indices = responses["drug_index"].to_numpy()
    expression = features["expression"][cell_indices]
    fingerprints = features["fingerprints"][drug_indices]
    X = np.concatenate([expression, fingerprints], axis=1)
    y = responses["response"].to_numpy(dtype=np.float32)
    return X, y


def get_drug_graph(drug_index, features):
    """Extract one graph and convert its global atom indices to local indices."""
    graphs = features["graphs"]
    start, end = graphs["atom_ptr"][drug_index:drug_index + 2]
    edge_start, edge_end = graphs["edge_ptr"][drug_index:drug_index + 2]
    return {
        "atom_features": graphs["atom_features"][start:end],
        "edge_index": graphs["edge_index"][:, edge_start:edge_end] - start,
        "edge_features": graphs["edge_features"][edge_start:edge_end],
    }
