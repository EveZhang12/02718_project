"""Independent evaluation and comparison with Model 2 after model freezing; no parameter updates or tuning."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

from model2.evaluate import paired_cell_bootstrap, weighted_spearman, interval, finite_mean
from model2.metrics import regression_metrics, per_drug_metrics
from model2.train import digest
from .data import Model3Data
from .train import load_checkpoint, predict

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"model3": "Model 3: molecular graph neural network", "model2": "Model 2: fingerprint neural network", "baseline": "Training drug-mean baseline"}
CN_COLUMNS = {"pair_id": "pair_id", "cell_id": "cell_id", "drug_id": "drug_id", "response": "observed_log_ic50",
              "model3": "model3_predicted_log_ic50", "model2": "model2_predicted_log_ic50", "baseline": "training_drug_mean_log_ic50"}



# Normalize legacy display labels only; numerical data are returned unchanged.
_LEGACY_LABELS = {
    "\u56fa\u5b9a\u9762\u677f\u836f\u7269\u6570": "n_panel_drugs",
    "\u5b9e\u9a8clog_IC50": "observed_log_ic50",
    "\u5bf9\u7167\u5b8f\u5e73\u5747RMSE\u768495%\u533a\u95f4": "baseline_macro_rmse_ci95",
    "\u6309\u7ec6\u80de\u8eab\u4efd\u914d\u5bf9\u91cd\u91c7\u6837\u7684\u767e\u5206\u4f4d\u533a\u95f4\uff1b\u56fa\u5b9a\u5df2\u8bad\u7ec3\u6a21\u578b\uff0c\u4e0d\u5305\u542b\u4e0d\u540c\u8bad\u7ec3\u79cd\u5b50\u7684\u53d8\u5316\u3002": "Percentile intervals from paired cell-line resampling of fixed trained models; variation across training seeds is not included.",
    "\u6837\u672cID": "pair_id",
    "\u6a21\u578bRMSE\u4e0a\u9650": "model_rmse_ci_upper",
    "\u6a21\u578bRMSE\u4e0b\u9650": "model_rmse_ci_lower",
    "\u6a21\u578bSpearman\u4e0a\u9650": "model_spearman_ci_upper",
    "\u6a21\u578bSpearman\u4e0b\u9650": "model_spearman_ci_lower",
    "\u6a21\u578b\u51cf\u5bf9\u7167RMSE\u4e0a\u9650": "rmse_difference_ci_upper",
    "\u6a21\u578b\u51cf\u5bf9\u7167RMSE\u4e0b\u9650": "rmse_difference_ci_lower",
    "\u6a21\u578b\u51cf\u5bf9\u7167\u5b8f\u5e73\u5747RMSE\u768495%\u533a\u95f4": "macro_rmse_difference_ci95",
    "\u6a21\u578b\u5b8f\u5e73\u5747RMSE\u768495%\u533a\u95f4": "model_macro_rmse_ci95",
    "\u6a21\u578b\u5b8f\u5e73\u5747Spearman\u768495%\u533a\u95f4": "model_macro_spearman_ci95",
    "\u6a21\u578b\u6587\u4ef6SHA256": "checkpoint_sha256",
    "\u6a21\u578b\u9884\u6d4blog_IC50": "predicted_log_ic50",
    "\u6d4b\u8bd5\u7ec6\u80de\u6570": "n_test_cells",
    "\u76f8\u5173\u6027\u6709\u6548\u91cd\u91c7\u6837\u6b21\u6570": "valid_spearman_bootstrap_replicates",
    "\u7ec6\u80de\u6570": "n_cells",
    "\u7ec6\u80de\u7cfbID": "cell_id",
    "\u836f\u7269ID": "drug_id",
    "\u89e3\u91ca": "explanation",
    "\u91cd\u91c7\u6837\u6b21\u6570": "bootstrap_replicates",
    "\u968f\u673a\u79cd\u5b50": "seed"
}

def _english_legacy_labels(value):
    if isinstance(value, dict):
        return {_LEGACY_LABELS.get(key, key): _english_legacy_labels(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_english_legacy_labels(item) for item in value]
    if isinstance(value, str):
        return _LEGACY_LABELS.get(value, value)
    return value


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def holm_correction(values, family_size):
    """Keep undefined p-values missing and conservatively retain the prespecified test-family size."""
    valid = [(i, float(p)) for i, p in enumerate(values) if p is not None]
    if len(valid) > family_size:
        raise ValueError("The number of defined tests exceeds the prespecified family size.")
    adjusted, previous = [None] * len(values), 0.
    for rank, (i, p) in enumerate(sorted(valid, key=lambda item: item[1])):
        previous = max(previous, min(1., (family_size-rank)*p))
        adjusted[i] = previous
    return adjusted


def align_reference(rows, reference):
    """Align by stable IDs rather than CSV row position, and require matching targets."""
    reference = reference.rename(columns=_LEGACY_LABELS)
    reference = reference.rename(columns={"pair_id": "pair_id", "cell_id": "cell_id", "drug_id": "drug_id",
        "observed_log_ic50": "reference_y", "predicted_log_ic50": "reference_prediction"})
    joined = rows[["pair_id", "cell_id", "drug_id", "response"]].merge(
        reference[["pair_id", "cell_id", "drug_id", "reference_y", "reference_prediction"]],
        on=["pair_id", "cell_id", "drug_id"], how="left", validate="one_to_one", sort=False)
    if len(reference) != len(rows) or not joined.pair_id.equals(rows.pair_id.reset_index(drop=True)) or not np.allclose(
        joined.response, joined.reference_y, atol=1e-12, rtol=0):
        raise ValueError("Saved Model 2 record identities, counts, or targets differ from the current frozen data.")
    if not np.isfinite(joined.reference_prediction).all():
        raise ValueError("Reference predictions contain missing or nonfinite values.")
    return joined.reference_prediction.to_numpy()


def paired_contrast(frame, panel_ids, first, second, replicates=1000, seed=1718):
    renamed = frame[["cell_id", "drug_id", "response", first, second]].rename(
        columns={first: "prediction", second: "baseline"})
    per_drug, summary = paired_cell_bootstrap(renamed, panel_ids, replicates, seed)
    per_drug = per_drug.rename(columns=_LEGACY_LABELS)
    summary = _english_legacy_labels(summary)
    summary["first_method"], summary["second_method"] = LABELS[first], LABELS[second]
    summary["difference_direction"] = "First method minus second method; negative RMSE differences and positive Spearman differences favor the first method."
    if second == "baseline":
        summary["spearman_difference_ci95"] = [None, None]
        summary["spearman_description"] = "The drug-mean baseline is constant within each drug, so the correlation difference is undefined."
        return per_drug, summary
    cells = np.asarray(sorted(frame.cell_id.unique()))
    mapping = {cell: i for i, cell in enumerate(cells)}
    counts = np.random.default_rng(seed).multinomial(len(cells), np.full(len(cells), 1/len(cells)), size=replicates)
    differences = []
    for drug in sorted(panel_ids):
        group = frame.loc[frame.drug_id.eq(drug)]
        weights = counts[:, [mapping[cell] for cell in group.cell_id]]
        ra = weighted_spearman(group.response.to_numpy(), group[first].to_numpy(), weights)
        rb = weighted_spearman(group.response.to_numpy(), group[second].to_numpy(), weights)
        differences.append(ra-rb)
        chosen = per_drug["drug_id"].eq(drug)
        bounds = interval(ra-rb)
        per_drug.loc[chosen, "spearman_difference_ci_lower"] = bounds[0]
        per_drug.loc[chosen, "spearman_difference_ci_upper"] = bounds[1]
    array = np.asarray(differences)
    valid_counts = np.isfinite(array).sum(0)
    means = np.divide(np.nansum(array, axis=0), valid_counts,
                      out=np.full(replicates, np.nan), where=valid_counts > 0)
    summary["spearman_difference_ci95"] = interval(means)
    summary["spearman_description"] = "For each resample, compute paired differences over drugs with defined correlations for both models; never replace undefined values with zero."
    summary["valid_spearman_bootstrap_replicates"] = int(np.isfinite(means).sum())
    return per_drug, summary


def evaluate(run_dir, reference_dir, data, replicates=1000):
    run_dir, reference_dir = Path(run_dir), Path(reference_dir)
    training = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    reference = json.loads((reference_dir / "metrics.json").read_text(encoding="utf-8"))
    for item in [training, reference]:
        if item["smoke_test_only"] or item["train_config"]["train_limit"] is not None or item["train_config"]["validation_limit"] is not None:
            raise ValueError("Formal model comparisons cannot use smoke-test models.")
    if training["train_config"] != reference["train_config"]:
        raise ValueError("The models have different training budgets or learning rules.")
    if training["data_manifest_sha256"] != reference["data_manifest_sha256"] or training["data_manifest_sha256"] != digest(data.shared.root / "manifest.json"):
        raise ValueError("The models use different data versions.")
    for name in ["expression_dim", "encoder_hidden", "embedding_dim", "head_hidden", "dropout"]:
        if training["model_config"][name] != reference["model_config"][name]:
            raise ValueError(f"Shared-module configurations differ: {name}")
    for name in ["model.py", "data.py", "train.py", "metrics.py", "evaluate.py"]:
        if digest(ROOT / "model2" / name) != reference["source_sha256"][name]:
            raise ValueError("Reused Model 2 code differs from its full-training record.")
    expected_reference = _english_legacy_labels(json.loads((reference_dir / "evaluation/\u8bc4\u4ef7\u7ed3\u679c.json").read_text(encoding="utf-8")))
    if digest(reference_dir / "best.pt") != expected_reference["checkpoint_sha256"]:
        raise ValueError("Model 2 weights differ from the original evaluation.")
    for name, expected in training["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Model 3 source code has changed since training: {name}")
    for split in ["train", "validation"]:
        a = pd.read_csv(run_dir / f"{split}_sample_ids.csv")
        b = pd.read_csv(reference_dir / f"{split}_sample_ids.csv")
        if not a.equals(b):
            raise ValueError("The models used different training or validation records.")
    model = load_checkpoint(run_dir / "best.pt", data)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != training["selected_epoch"]:
        raise ValueError("The Model 3 checkpoint does not match the selected epoch.")
    output = run_dir / "evaluation"
    output.mkdir(exist_ok=False)
    train, val = data.development_rows()
    # Open held-out test labels only after fixing the model and protocol; do not load external response tables.
    test = data.shared.rows("test")
    test_ids = set(data.shared.cells.loc[data.shared.cells.split.eq("test"), "cell_id"])
    if (set(test.cell_id) != test_ids or test_ids & (set(train.cell_id) | set(val.cell_id))
            or not set(test.drug_id) <= set(train.drug_id) or test.duplicated(["cell_id", "drug_id"]).any()):
        raise ValueError("The test split violates the frozen partition.")
    means = train.groupby("drug_id").response.mean()
    counts = train.groupby("drug_id").cell_id.nunique().to_dict()
    coverage = pd.read_csv(data.shared.root / "per_drug_coverage.csv")
    panel_ids = set(coverage.loc[coverage.internal_count_panel, "drug_id"])
    tables, drug_tables, summaries = {}, {}, []
    reference_hashes = {}
    for split, rows in [("training", train), ("validation", val), ("test", test)]:
        source = reference_dir / "evaluation" / {"training": "\u8bad\u7ec3\u96c6\u9884\u6d4b.csv", "validation": "\u9a8c\u8bc1\u96c6\u9884\u6d4b.csv", "test": "\u6d4b\u8bd5\u96c6\u9884\u6d4b.csv"}[split]
        p2 = align_reference(rows, pd.read_csv(source))
        reference_hashes[source.relative_to(ROOT).as_posix()] = digest(source)
        p3 = predict(model, data, rows, training["train_config"]["batch_size"]).prediction.to_numpy()
        frame = rows[["pair_id", "cell_id", "drug_id", "response"]].copy()
        frame["model3"], frame["model2"], frame["baseline"] = p3, p2, rows.drug_id.map(means).to_numpy()
        tables[split] = frame
        frame.rename(columns=CN_COLUMNS).to_csv(output / f"{split}_three_method_predictions.csv", index=False, encoding="utf-8-sig")
        drug_tables[split] = {}
        for key, label in LABELS.items():
            scores = regression_metrics(rows.response, frame[key])
            drug_tables[split][key] = per_drug_metrics(rows, frame[key].to_numpy(), counts)
            summaries.append({"dataset": split, "aggregation": "pooled", "model": label,
                              "n_records": len(rows), "n_cell_lines": rows.cell_id.nunique(), "n_drugs": rows.drug_id.nunique(),
                              "rmse": scores["rmse"], "spearman": scores["spearman"]})
    panel = None
    for key, label in LABELS.items():
        table = drug_tables["test"][key]
        selected = table.loc[table.drug_id.isin(panel_ids)].sort_values("drug_id")
        if len(selected) != len(panel_ids):
            raise ValueError("The evaluation panel is missing prespecified drugs.")
        renamed = selected[["drug_id", "n", "rmse", "spearman"]].rename(columns={"drug_id": "drug_id",
            "n": "n_test_cells", "rmse": f"{key}_RMSE", "spearman": f"{key}_Spearman"})
        panel = renamed if panel is None else panel.merge(renamed, on=["drug_id", "n_test_cells"], validate="one_to_one")
        summaries.append({"dataset": "test", "aggregation": "fixed_panel_per_drug_macro_average", "model": label,
                          "n_records": int(selected.n.sum()), "n_cell_lines": test.cell_id.nunique(), "n_drugs": len(selected),
                          "rmse": finite_mean(selected.rmse), "spearman": finite_mean(selected.spearman)})
    comparisons, tests = [], []
    for first, second in itertools.combinations(LABELS, 2):
        ci, summary = paired_contrast(tables["test"], panel_ids, first, second, replicates)
        summary["macro_rmse_difference"] = float((panel[f"{first}_RMSE"]-panel[f"{second}_RMSE"]).mean())
        summary["paired_macro_spearman_difference"] = finite_mean(panel[f"{first}_Spearman"]-panel[f"{second}_Spearman"])
        ci.to_csv(output / f"{first}_vs_{second}_per_drug_confidence_intervals.csv", index=False, encoding="utf-8-sig")
        comparisons.append(summary)
        for metric in ["RMSE", "Spearman"]:
            delta = (panel[f"{first}_{metric}"]-panel[f"{second}_{metric}"]).dropna().to_numpy()
            test_result = wilcoxon(delta, alternative="two-sided", zero_method="wilcox") if len(delta) and np.any(delta != 0) else None
            p = float(test_result.pvalue) if test_result else (1. if len(delta) else None)
            tests.append({"first_method": LABELS[first], "second_method": LABELS[second], "metric": metric,
                          "n_valid_drugs": len(delta), "raw_p_value": p,
                          "explanation": "Two-sided paired Wilcoxon signed-rank test" if len(delta) else "Within-drug correlation is undefined for the constant baseline, so the test is undefined."})
    adjusted = holm_correction([row["raw_p_value"] for row in tests], family_size=6)
    for row, p in zip(tests, adjusted):
        row["holm_adjusted_p_value"] = p
    cn_panel = panel.rename(columns={f"{key}_{metric}": f"{LABELS[key]}_{metric}" for key in LABELS for metric in ["RMSE", "Spearman"]})
    cn_panel.to_csv(output / "fixed_panel_three_method_per_drug_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(output / "three_method_metrics_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tests).to_csv(output / "across_drug_paired_tests.csv", index=False, encoding="utf-8-sig")
    result = clean({"model": "Model 3 GINE (graph isomorphism network with edge features)", "epochs_completed": training["epochs_completed"],
        "selected_epoch": training["selected_epoch"], "checkpoint_sha256": digest(run_dir / "best.pt"),
        "evaluation_code_sha256": digest(__file__), "test_response_sha256": digest(data.shared.root / "GDSC2_test.csv"),
        "model2_reference_prediction_sha256": reference_hashes, "summary": summaries, "paired_comparisons": comparisons, "across_drug_tests": tests,
        "test_family_description": "Six method-metric comparisons were prespecified. Four are defined; two correlations involving the constant baseline are undefined. Holm correction conservatively retains a family size of six. Adding Model 1 or external results requires a newly defined joint test family.",
        "comparability_checks": {"same_data_manifest": True, "identical_training_and_validation_records": True, "identical_training_configurations": True,
            "same_expression_encoder_and_prediction_head_code": True, "n_fixed_test_panel_drugs": len(panel_ids),
            "model2_parameters": reference["parameters"], "model3_parameters": training["parameters"],
            "configurations_per_model": 1, "external_labels_used": False},
        "limitations": "One seed and one frozen split are used, and Model 2 test results were already known; this is not a joint blind test. Parameter counts and runtime differ. Interpret statistical tests across correlated drugs cautiously. No clinical or cross-screen generalization conclusions have been established at this stage."})
    (output / "comparison_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"test_model3": summaries[6], "fixed_panel_model3": summaries[9],
                      "model3_minus_model2": comparisons[0]}, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "runs/model2_full_20261108")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/shared_data_v1")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.run_dir, args.reference_dir, Model3Data(args.data_root), args.bootstrap)
