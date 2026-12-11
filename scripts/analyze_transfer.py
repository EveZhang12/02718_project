"""Analyze drug classes and cross-screen transfer on identical held-out pairs."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from data_utils import DATA_DIR, load_responses

ROOT = Path(__file__).resolve().parents[1]
CLASS_DIR = ROOT / "reports/drug_class"
MATCH_DIR = ROOT / "reports/matched_transfer"
SEEDS = [608, 718, 828]
GROUPS = ["GDSC2_test", "CTRPv2_heldout_shared", "CTRPv2_naturally_new"]
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 718
MIN_CLASS_DRUGS = 3
BROAD_CLASSES = {"Other", "Unclassified", "Unmapped"}


def save(table, path):
    table = table.copy()
    if "seed" in table:
        table["seed"] = table["seed"].astype("Int64")
    table.to_csv(path, index=False)


def correlation(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return spearmanr(a, b).statistic


def annotate_drugs():
    """Link registry structures to original GDSC names and official names/aliases."""
    drugs = pd.read_csv(DATA_DIR / "drugs.csv")
    audit = pd.read_csv(DATA_DIR / "audit_provenance/drug_structure_audit.csv", dtype={"pubchem_id": str})
    names = pd.read_csv(ROOT / "metadata/GDSC2_drug_names.csv", dtype=str)
    original = audit.loc[audit.screen.eq("GDSC2") & audit.valid_smiles & ~audit.identity_conflict]
    original = original[["pubchem_id", "drug_key"]].merge(names, on="pubchem_id", validate="many_to_one")
    official = pd.read_csv(ROOT / "metadata/sanger_compounds.csv").fillna("")
    normalize = lambda s: re.sub("[^a-z0-9]", "", str(s).lower())
    aliases = {}
    for row in official.to_dict("records"):
        for name in [row["DRUG_NAME"]] + row["SYNONYMS"].split(","):
            if normalize(name):
                aliases.setdefault(normalize(name), []).append(row)
    records = []
    for drug in drugs.itertuples(index=False):
        source = original.loc[original.drug_key.eq(drug.drug_key)]
        keys = set(source.drug_name.map(normalize))
        hits = official.loc[official.DRUG_NAME.map(normalize).isin(keys)].to_dict("records")
        match = "exact_normalized_primary_name"
        if not hits:
            hits = [hit for key in keys for hit in aliases.get(key, [])]
            match = "exact_normalized_alias"
        pathways = sorted({hit["TARGET_PATHWAY"] for hit in hits if hit["TARGET_PATHWAY"]})
        records.append({
            "drug_id": drug.drug_id, "drug_index": drug.drug_index,
            "drug_name": " / ".join(sorted(set(source.drug_name))) or drug.drug_id,
            "source_pubchem_ids": " | ".join(sorted(set(source.pubchem_id))),
            "pathway": pathways[0] if len(pathways) == 1 else "Unmapped",
            "target": " | ".join(sorted({hit["TARGET"] for hit in hits if hit["TARGET"]})),
            "annotation_match": "ambiguous_pathway" if len(pathways) > 1 else match if hits else "unmatched",
            "sanger_drug_ids": " | ".join(sorted({str(hit["DRUG_ID"]) for hit in hits})),
        })
    result = pd.DataFrame(records)
    assert len(result) == len(drugs) and result.drug_id.is_unique
    save(result, CLASS_DIR / "drug_annotations.csv")
    return result


def completed_fits():
    """Read the current rebuild's frozen model results, including all three seeds."""
    for model in ["drug_mean", "ridge", "xgboost", "mlp", "gnn"]:
        for seed in ([None] if model in {"drug_mean", "ridge"} else SEEDS):
            if model == "drug_mean":
                prediction_path = ROOT / "reports/drug_mean/predictions.csv"
                metric_path = ROOT / "reports/drug_mean_per_drug.csv"
            else:
                folder = ROOT / "reports" / model
                if seed is not None:
                    folder = folder / f"seed_{seed}"
                prediction_path, metric_path = folder / "predictions.csv", folder / "per_drug.csv"
            predictions = pd.read_csv(prediction_path, float_precision="round_trip")
            if seed is not None:
                predictions["prediction"] = predictions.prediction.astype(np.float32)
            yield model, seed, predictions, pd.read_csv(metric_path)


def summarize_seeds(table, keys, metrics):
    """Average separately evaluated metrics; deterministic methods have one fit."""
    records = []
    for values, group in table.groupby(keys, sort=False, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        record = dict(zip(keys, values))
        record["fits"] = len(group)
        for name in ["drugs", "response_pairs", "cells", "interpret_class"]:
            if name in group:
                assert group[name].nunique() == 1
                record[name] = group[name].iloc[0]
        for metric in metrics:
            record[metric + "_mean"] = group[metric].mean()
            record[metric + "_sd"] = group[metric].std(ddof=1)
        records.append(record)
    return pd.DataFrame(records)


def main():
    CLASS_DIR.mkdir(parents=True, exist_ok=True)
    MATCH_DIR.mkdir(parents=True, exist_ok=True)
    annotations = annotate_drugs()
    annotation_columns = ["drug_id", "drug_name", "pathway"]
    train = load_responses("GDSC2_train")
    train_counts = train.groupby("drug_id").cell_id.nunique()
    test, external = load_responses("GDSC2_test"), load_responses("CTRPv2_heldout_shared")
    pairs = test[["cell_id", "drug_id", "response"]].merge(
        external[["cell_id", "drug_id", "response"]], on=["cell_id", "drug_id"],
        suffixes=("_gdsc", "_ctrp"), validate="one_to_one",
    ).sort_values(["cell_id", "drug_id"]).reset_index(drop=True)
    supplied = pd.read_csv(DATA_DIR / "matched_heldout_pairs.csv")
    assert set(zip(pairs.cell_id, pairs.drug_id)) == set(zip(supplied.cell_id, supplied.drug_id))
    matched_counts = pairs.groupby("drug_id").cell_id.nunique()
    eligible_drugs = sorted(matched_counts.index[
        matched_counts.ge(30) & train_counts.reindex(matched_counts.index).ge(50)
    ])
    pairs["response_change"] = pairs.response_ctrp - pairs.response_gdsc
    pairs["included_in_summary"] = pairs.drug_id.isin(eligible_drugs)
    pairs = pairs.merge(annotations[annotation_columns], on="drug_id", validate="many_to_one")
    save(pairs, MATCH_DIR / "matched_pairs.csv")
    panel = pairs.loc[pairs.included_in_summary]
    cells = sorted(panel.cell_id.unique())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # One cell draw is reused across drugs, screens, and models.
    weights = rng.multinomial(len(cells), np.full(len(cells), 1 / len(cells)), size=BOOTSTRAPS)

    def matrix(frame, column):
        return frame.pivot(index="cell_id", columns="drug_id", values=column).reindex(
            index=cells, columns=eligible_drugs,
        ).to_numpy(dtype=np.float64)

    observed_mask = np.isfinite(matrix(panel, "response_gdsc")).astype(float)
    denominators = weights @ observed_mask
    assert (denominators > 0).all()

    def boot_mean(values):
        return (weights @ np.nan_to_num(values, nan=0.0)) / denominators

    delta_boot = boot_mean(matrix(panel, "response_change"))
    agreement_boot = np.sqrt(boot_mean(matrix(panel.assign(square_change=panel.response_change**2), "square_change")))
    response_records = []
    for drug_id, group in pairs.groupby("drug_id", sort=True):
        record = {
            "drug_id": drug_id, "n_train_cells": int(train_counts.loc[drug_id]),
            "n_matched_cells": len(group), "included_in_summary": drug_id in eligible_drugs,
            "mean_response_change": group.response_change.mean(),
            "median_response_change": group.response_change.median(),
            "screen_agreement_rmse": np.sqrt(np.mean(group.response_change**2)),
            "screen_spearman": correlation(group.response_gdsc, group.response_ctrp),
            "mean_change_ci_lower": np.nan, "mean_change_ci_upper": np.nan,
        }
        if drug_id in eligible_drugs:
            index = eligible_drugs.index(drug_id)
            record["mean_change_ci_lower"], record["mean_change_ci_upper"] = np.quantile(delta_boot[:, index], [.025, .975])
        response_records.append(record)
    response_per_drug = pd.DataFrame(response_records).merge(
        annotations[annotation_columns], on="drug_id", validate="one_to_one",
    )
    save(response_per_drug, MATCH_DIR / "response_per_drug.csv")
    eligible_response = response_per_drug.loc[response_per_drug.included_in_summary]
    shift_ci = np.quantile(delta_boot.mean(axis=1), [.025, .975])
    agreement_ci = np.quantile(agreement_boot.mean(axis=1), [.025, .975])
    response_summary = pd.DataFrame([{
        "all_matched_pairs": len(pairs), "all_matched_cells": pairs.cell_id.nunique(),
        "all_matched_drugs": pairs.drug_id.nunique(),
        "eligible_pairs": len(panel), "eligible_cells": len(cells), "eligible_drugs": len(eligible_drugs),
        "pooled_median_response_change_all_pairs": pairs.response_change.median(),
        "macro_mean_response_change": eligible_response.mean_response_change.mean(),
        "macro_mean_change_ci_lower": shift_ci[0], "macro_mean_change_ci_upper": shift_ci[1],
        "macro_screen_agreement_rmse": eligible_response.screen_agreement_rmse.mean(),
        "macro_screen_agreement_rmse_ci_lower": agreement_ci[0], "macro_screen_agreement_rmse_ci_upper": agreement_ci[1],
        "macro_screen_spearman": eligible_response.screen_spearman.mean(),
        "bootstrap_resamples": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
    }])
    save(response_summary, MATCH_DIR / "response_summary.csv")

    native_class_records, matched_class_records = [], []
    metric_records, summary_records, consistency_records, prediction_tables = [], [], [], []
    for model, seed, predictions, existing_metrics in completed_fits():
        eligible_native = existing_metrics.loc[existing_metrics.included_in_summary].merge(
            annotations[annotation_columns], on="drug_id", validate="many_to_one",
        )
        for (dataset, pathway), group in eligible_native.groupby(["dataset", "pathway"], sort=True):
            native_class_records.append({
                "model": model, "seed": seed, "dataset": dataset, "pathway": pathway,
                "drugs": len(group), "response_pairs": group.response_pairs.sum(),
                "macro_rmse": group.rmse.mean(), "macro_spearman": group.spearman.mean(),
                "interpret_class": len(group) >= MIN_CLASS_DRUGS and pathway not in BROAD_CLASSES,
            })
        a = predictions.loc[predictions.dataset.eq("GDSC2_test"), ["cell_id", "drug_id", "response", "prediction"]]
        b = predictions.loc[predictions.dataset.eq("CTRPv2_heldout_shared"), ["cell_id", "drug_id", "response", "prediction"]]
        matched = pairs.merge(a.rename(columns={"response": "saved_response_gdsc"}), on=["cell_id", "drug_id"], validate="one_to_one")
        matched = matched.merge(
            b.rename(columns={"response": "saved_response_ctrp", "prediction": "saved_prediction_ctrp"}),
            on=["cell_id", "drug_id"], validate="one_to_one",
        )
        assert len(matched) == len(pairs)
        np.testing.assert_allclose(matched.response_gdsc, matched.saved_response_gdsc, atol=1e-12, rtol=0)
        np.testing.assert_allclose(matched.response_ctrp, matched.saved_response_ctrp, atol=1e-12, rtol=0)
        np.testing.assert_allclose(matched.prediction, matched.saved_prediction_ctrp, atol=2e-6, rtol=1e-6)
        consistency_records.append({
            "model": model, "seed": seed, "matched_pairs": len(matched),
            "max_saved_prediction_difference": np.max(np.abs(matched.prediction - matched.saved_prediction_ctrp)),
        })
        # Common inputs imply one prediction. Reuse the GDSC-side value for both targets.
        prediction_tables.append(matched[
            ["cell_id", "drug_id", "prediction", "saved_prediction_ctrp"]
        ].assign(model=model, seed=seed))
        eligible_matched = matched.loc[matched.included_in_summary].copy()
        eligible_matched["square_error_gdsc"] = (eligible_matched.prediction - eligible_matched.response_gdsc)**2
        eligible_matched["square_error_ctrp"] = (eligible_matched.prediction - eligible_matched.response_ctrp)**2
        gdsc_boot = np.sqrt(boot_mean(matrix(eligible_matched, "square_error_gdsc")))
        ctrp_boot = np.sqrt(boot_mean(matrix(eligible_matched, "square_error_ctrp")))
        change_boot = ctrp_boot - gdsc_boot
        per_drug_records = []
        for drug_id, group in matched.groupby("drug_id", sort=True):
            rmse_gdsc = np.sqrt(np.mean((group.prediction - group.response_gdsc)**2))
            rmse_ctrp = np.sqrt(np.mean((group.prediction - group.response_ctrp)**2))
            rho_gdsc = correlation(group.response_gdsc, group.prediction)
            rho_ctrp = correlation(group.response_ctrp, group.prediction)
            record = {
                "model": model, "seed": seed, "drug_id": drug_id,
                "n_train_cells": int(train_counts.loc[drug_id]), "n_matched_cells": len(group),
                "included_in_summary": drug_id in eligible_drugs,
                "rmse_gdsc": rmse_gdsc, "rmse_ctrp": rmse_ctrp, "rmse_change": rmse_ctrp-rmse_gdsc,
                "spearman_gdsc": rho_gdsc, "spearman_ctrp": rho_ctrp, "spearman_change": rho_ctrp-rho_gdsc,
            }
            for metric, draws in [("rmse_gdsc",gdsc_boot),("rmse_ctrp",ctrp_boot),("rmse_change",change_boot)]:
                ci = np.quantile(draws[:,eligible_drugs.index(drug_id)], [.025,.975]) if drug_id in eligible_drugs else [np.nan,np.nan]
                record[metric+"_ci_lower"], record[metric+"_ci_upper"] = ci
            per_drug_records.append(record)
        per_drug = pd.DataFrame(per_drug_records).merge(annotations[annotation_columns],on="drug_id",validate="one_to_one")
        metric_records.append(per_drug)
        scored = per_drug.loc[per_drug.included_in_summary]
        record = {"model":model,"seed":seed,"drugs":len(scored),"response_pairs":len(panel),"cells":len(cells)}
        for metric, values in [("rmse_gdsc",gdsc_boot),("rmse_ctrp",ctrp_boot),("rmse_change",change_boot)]:
            record["macro_"+metric] = scored[metric].mean()
            record["macro_"+metric+"_ci_lower"], record["macro_"+metric+"_ci_upper"] = np.quantile(values.mean(axis=1), [.025,.975])
        for metric in ["spearman_gdsc","spearman_ctrp","spearman_change"]:
            record["macro_"+metric] = scored[metric].mean()
        summary_records.append(record)
        for pathway, group in scored.groupby("pathway",sort=True):
            indices = [eligible_drugs.index(drug_id) for drug_id in group.drug_id]
            record = {
                "model":model,"seed":seed,"pathway":pathway,"drugs":len(group),
                "response_pairs":group.n_matched_cells.sum(),
                "interpret_class":len(group)>=MIN_CLASS_DRUGS and pathway not in BROAD_CLASSES,
            }
            for metric in ["rmse_gdsc","rmse_ctrp","rmse_change","spearman_gdsc","spearman_ctrp","spearman_change"]:
                record["macro_"+metric] = group[metric].mean()
            record["macro_rmse_change_ci_lower"],record["macro_rmse_change_ci_upper"] = np.quantile(
                change_boot[:,indices].mean(axis=1),[.025,.975],
            )
            matched_class_records.append(record)
        print(f"Analyzed {model}, seed={seed}: {len(scored)} matched drugs",flush=True)

    save(pd.concat(prediction_tables,ignore_index=True),MATCH_DIR/"predictions.csv")
    save(pd.DataFrame(consistency_records),MATCH_DIR/"prediction_consistency.csv")
    save(pd.concat(metric_records,ignore_index=True),MATCH_DIR/"model_per_drug.csv")
    by_seed = pd.DataFrame(summary_records)
    save(by_seed,MATCH_DIR/"summary_by_seed.csv")
    metrics = ["macro_"+metric for metric in ["rmse_gdsc","rmse_ctrp","rmse_change","spearman_gdsc","spearman_ctrp","spearman_change"]]
    save(summarize_seeds(by_seed,["model"],metrics),MATCH_DIR/"stability_summary.csv")
    native = pd.DataFrame(native_class_records)
    matched_class = pd.DataFrame(matched_class_records)
    save(native,CLASS_DIR/"group_metrics_by_seed.csv")
    save(summarize_seeds(native,["model","dataset","pathway"],["macro_rmse","macro_spearman"]),CLASS_DIR/"group_summary.csv")
    save(matched_class,CLASS_DIR/"matched_transfer_by_seed.csv")
    save(summarize_seeds(matched_class,["model","pathway"],metrics),CLASS_DIR/"matched_transfer_summary.csv")
    coverage = annotations.groupby("pathway").agg(registry_drugs=("drug_id","nunique")).reset_index()
    reference = pd.read_csv(ROOT/"reports/ridge/per_drug.csv")
    for dataset in GROUPS:
        counts = reference.loc[reference.dataset.eq(dataset) & reference.included_in_summary].merge(
            annotations[["drug_id","pathway"]],on="drug_id",validate="one_to_one",
        ).groupby("pathway").drug_id.nunique()
        coverage[dataset+"_drugs"] = coverage.pathway.map(counts).fillna(0).astype(int)
    counts = annotations.loc[annotations.drug_id.isin(eligible_drugs)].groupby("pathway").drug_id.nunique()
    coverage["matched_drugs"] = coverage.pathway.map(counts).fillna(0).astype(int)
    coverage["interpret_matched_class"] = coverage.matched_drugs.ge(MIN_CLASS_DRUGS) & ~coverage.pathway.isin(BROAD_CLASSES)
    save(coverage,CLASS_DIR/"class_coverage.csv")
    print(response_summary.to_string(index=False),flush=True)
    print("Drug-class and matched-pair analyses completed; no model retraining or response calibration.",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
