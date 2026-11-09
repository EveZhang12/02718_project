"""Per-drug metrics. Undefined Spearman is explicit, never replaced with zero."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def regression_metrics(y, prediction):
    y, p = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("Metrics require nonempty, finite, aligned one-dimensional arrays")
    reason = None
    if len(y) < 3:
        reason = "fewer_than_3_observations"
    elif np.unique(y).size < 2:
        reason = "constant_target"
    elif np.unique(p).size < 2:
        reason = "constant_prediction"
    return {"n": len(y), "rmse": float(np.sqrt(np.mean((y-p)**2))),
            "spearman": float(spearmanr(y,p).statistic) if reason is None else None,
            "spearman_undefined_reason": reason}


def per_drug_metrics(rows, prediction, training_counts=None):
    if len(rows) != len(prediction):
        raise ValueError("Prediction and row lengths differ")
    frame = rows[["cell_id", "drug_id", "response"]].copy()
    frame["prediction"] = prediction
    records = []
    for drug, group in frame.groupby("drug_id", sort=True):
        if group.cell_id.duplicated().any():
            raise ValueError("Per-drug metrics require one observation per cell; evaluate screens/groups separately")
        record = {"drug_id": drug, **regression_metrics(group.response, group.prediction)}
        record["n_training_cells"] = int(training_counts.get(drug, 0)) if training_counts is not None else None
        record["count_floor_met"] = bool(record["n_training_cells"] >= 50 and len(group) >= 30) if training_counts is not None else None
        records.append(record)
    return pd.DataFrame(records)

