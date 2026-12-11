"""Continue the pinned GDSC2/CTRPv2 audit and freeze shared model inputs.

The verify command checks a frozen bundle. The build command consumes the
raw archives' extracted tables and the original audit notebook's outputs.
"""

# %% Imports and frozen choices
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import platform
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RELEASE = "21805736"
SEED = 718
TEST_FRACTION = 0.20
VALIDATION_FRACTION_OF_REMAINDER = 0.15
N_GENES = 5000
FP_BITS = 2048
FP_RADIUS = 2
TARGET = "LN_IC50_curvecurator"
EXTERNAL_GROUPS = ["heldout_shared_cells", "naturally_new_cells", "QC_excluded_GDSC_cells",
                   "training_seen_cells", "validation_seen_cells"]
UNSEEN_GROUPS = EXTERNAL_GROUPS[:3]
DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "data/shared_data_v1"

def require(condition, message):
    if not bool(condition):
        raise ValueError(message)

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()

def write_csv(frame, path):
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")

def read_ids_csv(path):
    return pd.read_csv(path, dtype={"cell_id": "string", "pubchem_id": "string",
                                    "cellosaurus_id": "string", "cell_line_name": "string"})


def check_seeded_split(split):
    """Verify the original partition without assigning a new one."""
    require(split["cell_id"].notna().all() and split["cell_id"].is_unique, "Invalid split IDs.")
    require(set(split["split"]) == {"train", "validation", "test"}, "Invalid split labels.")
    ids = np.asarray(sorted(split["cell_id"].astype(str)), dtype=object)
    permuted = np.random.default_rng(SEED).permutation(ids)
    n_test = max(1, int(np.ceil(len(ids) * TEST_FRACTION)))
    n_val = max(1, int(np.ceil((len(ids) - n_test) * VALIDATION_FRACTION_OF_REMAINDER)))
    expected = {str(c): "test" for c in permuted[:n_test]}
    expected.update({str(c): "validation" for c in permuted[n_test:n_test + n_val]})
    expected.update({str(c): "train" for c in permuted[n_test + n_val:]})
    require(split["split"].eq(split["cell_id"].map(expected)).all(),
            "Saved cell IDs differ from the audit's seeded split.")


# %% Load the audit without changing its cohort or partition
def load_audit(data_dir, audit_dir):
    data_dir, audit_dir = Path(data_dir), Path(audit_dir)
    required = [audit_dir / "audit_manifest.json", audit_dir / "cell_line_split.csv",
                audit_dir / "drug_structure_audit.csv", audit_dir / "CTRPv2_external_groups.csv"]
    required += [audit_dir / f"GDSC2_{s}.csv" for s in ["train", "validation", "test"]]
    required += [data_dir / s / f"{s}.csv" for s in ["GDSC2", "CTRPv2"]]
    required += [data_dir / "CTRPv2" / "gene_expression.csv"]
    for path in required:
        require(path.is_file(), f"Missing {path}. Run the original audit first, from this project directory.")
    manifest = json.loads((audit_dir / "audit_manifest.json").read_text())
    require(str(manifest["record_id"]) == RELEASE, "Unexpected source release.")
    require(manifest["target"] == TARGET and manifest["expression_source"] == "CTRPv2",
            "The audit uses a different response or expression source.")
    require(manifest["seed"] == SEED and manifest["test_fraction"] == TEST_FRACTION
            and manifest["validation_fraction_of_remaining"] == VALIDATION_FRACTION_OF_REMAINDER,
            "The audit's split settings differ from the frozen project settings.")
    split = read_ids_csv(audit_dir / "cell_line_split.csv").sort_values("cell_id").reset_index(drop=True)
    check_seeded_split(split)
    gdsc = {}
    for label in ["train", "validation", "test"]:
        table = read_ids_csv(audit_dir / f"GDSC2_{label}.csv")
        require(set(table["cell_id"]) == set(split.loc[split["split"].eq(label), "cell_id"]),
                f"{label} response rows and cell manifest disagree.")
        require(not table.duplicated(["cell_id", "drug_key"]).any(), "Duplicate response pair.")
        require(np.isfinite(table["response"]).all(), "Nonfinite response in audit cohort.")
        gdsc[label] = table
    external = read_ids_csv(audit_dir / "CTRPv2_external_groups.csv")
    require(set(external["evaluation_group"]).issubset(EXTERNAL_GROUPS), "Unknown external group.")
    require(not external.duplicated(["cell_id", "drug_key"]).any(), "Duplicate external pair.")
    trained_drugs = set(gdsc["train"]["drug_key"])
    for label, frame in {**gdsc, "CTRPv2": external}.items():
        require(set(frame["drug_key"]).issubset(trained_drugs), f"{label} contains drugs absent from training.")
    return split, gdsc, external, manifest

# %% Response annotations and common row indices
def make_registries(split, gdsc, external):
    from rdkit import Chem

    all_rows = pd.concat([*gdsc.values(), external], ignore_index=True)
    smiles = sorted(all_rows["drug_key"].unique())
    drugs = pd.DataFrame({"drug_key": smiles, "canonical_smiles": smiles})
    drugs["drug_id"] = ["DRUG_" + hashlib.sha256(s.encode()).hexdigest()[:16] for s in smiles]
    require(drugs["drug_id"].is_unique, "Drug hash collision.")
    drugs["drug_index"] = np.arange(len(drugs), dtype=np.int64)
    alias = all_rows.groupby("drug_key")["pubchem_id"].agg(lambda s: " | ".join(sorted(set(s.dropna().astype(str)))))
    drugs["source_pubchem_ids"] = drugs["drug_key"].map(alias)
    drugs["present_in_external"] = drugs["drug_key"].isin(set(external["drug_key"]))
    drugs["n_fragments"] = [len(Chem.GetMolFrags(Chem.MolFromSmiles(s))) for s in smiles]
    names = all_rows.groupby("cell_id")["cell_line_name"].agg(lambda s: " | ".join(sorted(set(s.dropna().astype(str)))))
    cells = pd.DataFrame({"cell_id": sorted(all_rows["cell_id"].unique())})
    cells["cell_index"] = np.arange(len(cells), dtype=np.int64)
    cells["cell_line_names"] = cells["cell_id"].map(names)
    cells = cells.merge(split[["cell_id", "split"]], on="cell_id", how="left", validate="one_to_one")
    cells["split"] = cells["split"].fillna("external_only")
    group_map = external[["cell_id", "evaluation_group"]].drop_duplicates()
    require(group_map["cell_id"].is_unique, "One external cell is in multiple groups.")
    cells = cells.merge(group_map, on="cell_id", how="left", validate="one_to_one")
    return cells, drugs

def annotate_responses(frame, screen, label, data_dir, cells, drugs):
    source_path = Path(data_dir) / screen / f"{screen}.csv"
    columns = ["cellosaurus_id", "cell_line_name", "pubchem_id", TARGET, "IC50_curvecurator",
               "min_dose_M", "max_dose_M", "Regulation", "R2", "RMSE", "SignalQuality"]
    header = pd.read_csv(source_path, nrows=0).columns
    columns = [c for c in columns if c in header]
    source = pd.read_csv(source_path, usecols=columns,
                         dtype={"cellosaurus_id": "string", "cell_line_name": "string", "pubchem_id": "string"},
                         low_memory=False)
    source["source_row_index"] = np.arange(len(source), dtype=np.int64)
    source["cell_line_name"] = source["cell_line_name"].str.strip()
    source["pubchem_id"] = source["pubchem_id"].str.strip().str.replace(",", "", regex=False)
    keys = ["cell_line_name", "pubchem_id"]
    # The audit quarantined duplicate canonical pairs after finite-target filtering.
    source = source.loc[np.isfinite(pd.to_numeric(source[TARGET], errors="coerce"))].copy()
    source = source.merge(frame[keys].drop_duplicates(), on=keys, how="inner", validate="many_to_one")
    require(not source.duplicated(keys).any(), f"Ambiguous raw row in {screen}.")
    result = frame.merge(source, on=keys, how="left", validate="one_to_one")
    require(result["source_row_index"].notna().all(), "Audit response is missing its raw source row.")
    require(result["cellosaurus_id"].eq(result["cell_id"]).all(), "Raw response accession conflicts with audit mapping.")
    require(np.allclose(result["response"], result[TARGET], rtol=0, atol=1e-12), "Audit target changed.")
    for c in ["IC50_curvecurator", "min_dose_M", "max_dose_M"]:
        result[c] = pd.to_numeric(result[c], errors="coerce")
    ic50, lo, hi = [result[c].to_numpy(float) for c in ["IC50_curvecurator", "min_dose_M", "max_dose_M"]]
    require((np.isfinite(ic50) & (ic50 > 0)).all(), "Finite log-IC50 has no positive linear value.")
    require(np.allclose(np.log(ic50 * 1e6), result["response"], rtol=0, atol=1e-5), "Pinned IC50 units no longer agree.")
    checkable = np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi >= lo)
    result["dose_range_status"] = np.select([~checkable, checkable & (ic50 < lo), checkable & (ic50 > hi)],
                                             ["not_checkable", "below_range", "above_range"], default="within_range")
    result["is_outside_tested_range"] = result["dose_range_status"].isin(["below_range", "above_range"])
    result["response_unit"] = "ln(IC50 / 1 uM)"
    result["split"] = label
    result = result.merge(cells[["cell_id", "cell_index"]], on="cell_id", validate="many_to_one")
    result = result.merge(drugs[["drug_key", "drug_id", "drug_index"]], on="drug_key", validate="many_to_one")
    result["pair_id"] = screen + "|" + result["cell_id"] + "|" + result["drug_id"]
    result["source_row_index"] = result["source_row_index"].astype(np.int64)
    result = result.sort_values(["cell_index", "drug_index"]).reset_index(drop=True)
    front = ["pair_id", "screen", "split", "cell_id", "cell_index", "drug_id", "drug_index", "response"]
    if "evaluation_group" in result:
        front.append("evaluation_group")
    return result[front + [c for c in result if c not in front]]

# %% Expression: one source, one fit on unique training cells
def load_common_expression(data_dir, cell_ids):
    path = Path(data_dir) / "CTRPv2" / "gene_expression.csv"
    with path.open(newline="") as handle:
        header = next(csv.reader(handle))
    require(len(header) == len(set(header)), "Duplicate source gene names need explicit resolution.")
    meta_columns = {"cellosaurus_id", "cell_line_name", "Unnamed: 0", "index"}
    genes = [g for g in header if g not in meta_columns]
    frame = pd.read_csv(path, dtype={**{g: "float32" for g in genes},
                                     "cellosaurus_id": "string", "cell_line_name": "string"})
    frame["cellosaurus_id"] = frame["cellosaurus_id"].str.strip()
    require(not frame.loc[frame["cellosaurus_id"].isin(cell_ids), "cellosaurus_id"].duplicated().any(),
            "Duplicate common-source profiles in the model cohort.")
    indexed = frame.set_index("cellosaurus_id")
    require(set(cell_ids).issubset(set(indexed.index)), "Common expression is missing model cells.")
    raw = indexed.loc[list(cell_ids), genes].to_numpy(dtype=np.float32)
    require(np.isfinite(raw).all() and (raw >= 0).all(), "Expression must be complete, nonnegative TPMs.")
    # Source is gene-level Salmon TPM, not a previously logged matrix.
    logged = np.log2(raw.astype(np.float64) + 1).astype(np.float32)
    return np.asarray(genes, dtype=str), logged

def fit_expression(logged_train, genes, n_genes=N_GENES):
    """Accept training cells only; each cell contributes once regardless of response count."""
    values = np.asarray(logged_train, dtype=np.float64)
    require(np.isfinite(values).all(), "Nonfinite training expression.")
    mean = values.mean(axis=0)
    variance = values.var(axis=0, ddof=0)
    usable = variance > 0
    eligible_indices = np.flatnonzero(usable)
    # Descending variance with gene-name tie breaking, independent of source row order.
    ordering = np.lexsort((np.asarray(genes)[eligible_indices], -variance[eligible_indices]))
    selected = eligible_indices[ordering[:n_genes]]
    require(len(selected) == n_genes, "Fewer variable genes than the planned feature count.")
    return {"selected_indices": selected, "genes": np.asarray(genes)[selected],
            "mean": mean[selected], "scale": np.sqrt(variance[selected]),
            "all_training_variance": variance, "all_training_mean": mean,
            "zero_variance_genes": int((~usable).sum())}

def transform_expression(logged, params):
    return ((np.asarray(logged[:, params["selected_indices"]], dtype=np.float64)
             - params["mean"]) / params["scale"]).astype(np.float32)

def prepare_expression(data_dir, cells, out):
    genes, logged = load_common_expression(data_dir, cells["cell_id"].astype(str).tolist())
    training_mask = cells["split"].eq("train").to_numpy()
    params = fit_expression(logged[training_mask], genes)
    transformed = transform_expression(logged, params)
    np.savez_compressed(out / "expression_features.npz", X=transformed,
                        cell_ids=cells["cell_id"].to_numpy(dtype=str), genes=params["genes"])
    # Label-free, unsupervised base transform only: use this file to refit within any later CV folds.
    np.savez_compressed(out / "expression_log2_tpm_all_genes.npz", X=logged,
                        cell_ids=cells["cell_id"].to_numpy(dtype=str), genes=genes)
    np.savez_compressed(out / "expression_preprocessor.npz", genes=params["genes"],
                        selected_indices=params["selected_indices"], source_genes=genes,
                        mean=params["mean"], scale=params["scale"],
                        fit_cell_ids=cells.loc[training_mask, "cell_id"].to_numpy(dtype=str))
    stats = pd.DataFrame({"gene": genes, "training_mean_log2_tpm": params["all_training_mean"],
                          "training_variance_log2_tpm": params["all_training_variance"]})
    stats["selected_rank"] = pd.array([pd.NA] * len(stats), dtype="Int64")
    stats.loc[params["selected_indices"], "selected_rank"] = np.arange(1, N_GENES + 1)
    write_csv(stats, out / "gene_training_statistics.csv")
    write_csv(pd.DataFrame({"feature_index": np.arange(N_GENES), "gene": params["genes"],
                            "training_mean": params["mean"], "training_scale": params["scale"]}),
              out / "selected_genes.csv")
    return {"source_genes": len(genes), "selected_genes": N_GENES,
            "zero_variance_training_genes": params["zero_variance_genes"],
            "fit_cells": int(training_mask.sum()), "represented_cells": len(cells),
            "imputation": "none; complete profiles required by the audit"}

# %% Drug inputs: fingerprints and graphs from identical canonical molecules
ATOM_CATEGORIES = {
    "atomic_number": [1, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17, 19, 20, 26, 29, 30, 35, 53],
    "degree": [0, 1, 2, 3, 4, 5, 6], "formal_charge": [-2, -1, 0, 1, 2],
    "total_hydrogens": [0, 1, 2, 3, 4],
    "hybridization": ["SP", "SP2", "SP3", "SP3D", "SP3D2"],
    "chirality": ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW"]}
BOND_CATEGORIES = {"bond_type": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"],
                   "stereo": ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS"]}

def one_hot(value, categories):
    return [float(value == c) for c in categories] + [float(value not in categories)]

def atom_features(atom):
    values = [atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(), atom.GetTotalNumHs(),
              str(atom.GetHybridization()), str(atom.GetChiralTag())]
    result = []
    for value, categories in zip(values, ATOM_CATEGORIES.values()):
        result.extend(one_hot(value, categories))
    return result + [float(atom.GetIsAromatic()), float(atom.IsInRing()), atom.GetMass() / 100.0]

def bond_features(bond):
    return (one_hot(str(bond.GetBondType()), BOND_CATEGORIES["bond_type"])
            + one_hot(str(bond.GetStereo()), BOND_CATEGORIES["stereo"])
            + [float(bond.GetIsConjugated()), float(bond.IsInRing())])

def prepare_drug_inputs(drugs, out):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS,
                                                           includeChirality=True)
    fingerprints = np.zeros((len(drugs), FP_BITS), dtype=np.uint8)
    atoms, edges, bonds = [], [], []
    atom_ptr, edge_ptr = [0], [0]
    for i, smiles in enumerate(drugs["canonical_smiles"]):
        mol = Chem.MolFromSmiles(smiles)
        require(mol is not None and mol.GetNumAtoms() > 0, "Invalid canonical molecule.")
        require(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) == smiles,
                "Canonical SMILES changed under this RDKit version.")
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), fingerprints[i])
        atoms.extend(atom_features(a) for a in mol.GetAtoms())
        offset = atom_ptr[-1]
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx() + offset, b.GetEndAtomIdx() + offset
            edges.extend([[u, v], [v, u]])
            feat = bond_features(b)
            bonds.extend([feat, feat])
        atom_ptr.append(len(atoms)); edge_ptr.append(len(edges))
    drug_ids = drugs["drug_id"].to_numpy(dtype=str)
    atom_dim = sum(len(x) + 1 for x in ATOM_CATEGORIES.values()) + 3
    bond_dim = sum(len(x) + 1 for x in BOND_CATEGORIES.values()) + 2
    np.savez_compressed(out / "drug_fingerprints.npz", X=fingerprints, drug_ids=drug_ids)
    np.savez_compressed(out / "drug_graphs.npz", drug_ids=drug_ids,
                        atom_features=np.asarray(atoms, dtype=np.float32).reshape(-1, atom_dim),
                        edge_index=np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
                        edge_features=np.asarray(bonds, dtype=np.float32).reshape(-1, bond_dim),
                        atom_ptr=np.asarray(atom_ptr, dtype=np.int64), edge_ptr=np.asarray(edge_ptr, dtype=np.int64))
    schema = {"fingerprint": {"kind": "Morgan binary", "radius": FP_RADIUS, "bits": FP_BITS,
                               "includeChirality": True, "useBondTypes": True},
              "graph": {"atom_one_hot_fields_in_order": ATOM_CATEGORIES,
                         "atom_scalar_fields_in_order": ["aromatic", "in_ring", "atomic_mass_divided_by_100"],
                         "bond_one_hot_fields_in_order": BOND_CATEGORIES,
                         "bond_scalar_fields_in_order": ["conjugated", "in_ring"],
                         "each_categorical_field_has_final_other_bucket": True,
                         "atom_feature_dimension": atom_dim, "bond_feature_dimension": bond_dim,
                         "edges": "two directed edges per bond; global atom indices; no self loops added",
                         "hydrogens": "RDKit default implicit hydrogens; explicit source atoms preserved",
                         "salt_rule": "retain every fragment; no neutralization, tautomer or stereoisomer collapsing"}}
    (out / "chemical_feature_schema.json").write_text(json.dumps(schema, indent=2))
    return schema

# %% Evaluation panels and export checks
def make_coverage(gdsc, external, drugs):
    groups = {"gdsc_train": gdsc["train"], "gdsc_validation": gdsc["validation"], "gdsc_test": gdsc["test"]}
    groups.update({"ctrp_" + g: external.loc[external["evaluation_group"].eq(g)] for g in EXTERNAL_GROUPS})
    coverage = drugs[["drug_id", "drug_key", "present_in_external"]].set_index("drug_id")
    for name, table in groups.items():
        coverage["n_" + name] = table.groupby("drug_id")["cell_id"].nunique().reindex(coverage.index, fill_value=0)
    matched = gdsc["test"].merge(external.loc[external["evaluation_group"].eq("heldout_shared_cells")],
                                   on=["cell_id", "drug_id"], suffixes=("_gdsc", "_ctrp"), validate="one_to_one")
    coverage["n_identical_heldout_pairs"] = matched.groupby("drug_id")["cell_id"].nunique().reindex(coverage.index, fill_value=0)
    coverage["internal_count_panel"] = (coverage["n_gdsc_train"] >= 50) & (coverage["n_gdsc_test"] >= 30)
    coverage["matched_external_count_panel"] = ((coverage["n_gdsc_train"] >= 50)
                                                & (coverage["n_identical_heldout_pairs"] >= 30))
    coverage["natural_external_count_panel"] = ((coverage["n_gdsc_train"] >= 50)
                                                & (coverage["n_ctrp_naturally_new_cells"] >= 30))
    return coverage.reset_index(), matched

def verify_bundle(out, check_hashes=True):
    """Verify row alignment, split isolation, training-only fitting, and graph boundaries."""
    out = Path(out)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(str(manifest["record_id"]) == RELEASE and manifest["target"] == TARGET,
            "Unexpected source release or target.")
    if check_hashes:
        for name, expected in manifest["output_sha256"].items():
            require(sha256(out / name) == expected, f"File changed after freezing: {name}")
    cells, drugs = read_ids_csv(out / "cells.csv"), pd.read_csv(out / "drugs.csv")
    split = read_ids_csv(out / "cell_line_split.csv")
    check_seeded_split(split)
    groups = {label: read_ids_csv(out / f"GDSC2_{label}.csv") for label in ["train", "validation", "test"]}
    external = read_ids_csv(out / "CTRPv2_external_groups.csv")
    sets = {k: set(v["cell_id"]) for k, v in groups.items()}
    require(not (sets["train"] & sets["validation"] or sets["train"] & sets["test"] or sets["validation"] & sets["test"]),
            "Cell-line leakage between development splits.")
    for label, cell_ids in sets.items():
        require(cell_ids == set(split.loc[split["split"].eq(label), "cell_id"]),
                f"GDSC2 {label} responses disagree with the saved split.")
        require(cell_ids == set(cells.loc[cells["split"].eq(label), "cell_id"]),
                f"GDSC2 {label} responses disagree with the feature registry.")
    for label, table in {**groups, "external": external}.items():
        require(table["pair_id"].is_unique and not table.duplicated(["cell_id", "drug_id"]).any(),
                f"Duplicate {label} pair.")
        require(np.isfinite(table["response"]).all(), "Nonfinite target.")
        require(table["cell_index"].between(0, len(cells) - 1).all(), "Invalid expression index.")
        require(table["drug_index"].between(0, len(drugs) - 1).all(), "Invalid drug index.")
        require(np.array_equal(cells["cell_id"].to_numpy()[table["cell_index"]], table["cell_id"].to_numpy()),
                "Expression cell indices do not match response rows.")
        require(np.array_equal(drugs["drug_id"].to_numpy()[table["drug_index"]], table["drug_id"].to_numpy()),
                "Drug indices do not match response rows.")
        require(set(table["drug_id"]).issubset(set(groups["train"]["drug_id"])), "Untrained evaluation drug.")
    require(set(external.loc[external["evaluation_group"].isin(UNSEEN_GROUPS), "cell_id"]).isdisjoint(sets["train"] | sets["validation"]),
            "External unseen group contains development cells.")
    require(set(external.loc[external["evaluation_group"].eq("heldout_shared_cells"), "cell_id"]).issubset(sets["test"]),
            "External holdout group disagrees with test IDs.")
    naturally_new = set(external.loc[external["evaluation_group"].eq("naturally_new_cells"), "cell_id"])
    require(naturally_new.isdisjoint(set.union(*sets.values())),
            "A naturally new CTRPv2 cell is present in a GDSC2 split.")
    for label, group in [("train", "training_seen_cells"), ("validation", "validation_seen_cells")]:
        require(set(external.loc[external["evaluation_group"].eq(group), "cell_id"]).issubset(sets[label]), "External seen group mismatch.")
    model_columns = ["pair_id", "cell_id", "cell_index", "drug_id", "drug_index", "response", "is_outside_tested_range"]
    for group in EXTERNAL_GROUPS:
        subset = read_ids_csv(out / f"CTRPv2_{group}.csv")
        combined = external.loc[external["evaluation_group"].eq(group), model_columns].reset_index(drop=True)
        require(subset[model_columns].equals(combined), f"External subset differs from its combined rows: {group}.")
    features = np.load(out / "expression_features.npz", allow_pickle=False)
    base = np.load(out / "expression_log2_tpm_all_genes.npz", allow_pickle=False)
    params = np.load(out / "expression_preprocessor.npz", allow_pickle=False)
    x, logged, genes = features["X"], base["X"], base["genes"]
    require(np.array_equal(features["cell_ids"], cells["cell_id"].to_numpy(dtype=str)), "Expression cell order changed.")
    require(np.array_equal(base["cell_ids"], features["cell_ids"]), "Base expression rows do not match.")
    training_mask = cells["split"].eq("train").to_numpy()
    require(np.array_equal(params["fit_cell_ids"], cells.loc[training_mask, "cell_id"].to_numpy(dtype=str)),
            "Expression preprocessing used a different set or order of training cells.")
    # Independent re-fit uses all genes, not the already selected 5,000.
    refit = fit_expression(logged[training_mask], genes)
    require(np.array_equal(params["source_genes"], genes), "Source gene order differs.")
    require(np.array_equal(params["selected_indices"], refit["selected_indices"]), "Selected gene indices differ.")
    require(np.array_equal(refit["genes"], features["genes"]), "Gene selection is not reproducible from training cells.")
    require(np.array_equal(params["genes"], features["genes"]), "Scaler gene order differs.")
    require(np.allclose(refit["mean"], params["mean"], rtol=0, atol=1e-12)
            and np.allclose(refit["scale"], params["scale"], rtol=0, atol=1e-12), "Saved training statistics differ.")
    reproduced = transform_expression(logged, refit)
    require(np.isfinite(x).all() and np.allclose(x, reproduced, rtol=0, atol=1e-6),
            "Expression values do not reproduce from the saved training fit.")
    require(np.abs(x[training_mask].astype(float).mean(0)).max() < 1e-5, "Training expression is not centered.")
    require(np.abs(x[training_mask].astype(float).std(0) - 1).max() < 1e-5, "Training expression is not scaled.")
    fp, graph = [np.load(out / name, allow_pickle=False) for name in ["drug_fingerprints.npz", "drug_graphs.npz"]]
    require(np.array_equal(fp["drug_ids"], drugs["drug_id"].to_numpy()), "Fingerprint row order differs.")
    require(np.array_equal(graph["drug_ids"], fp["drug_ids"]), "Graph and fingerprint molecules differ.")
    require(fp["X"].shape == (len(drugs), FP_BITS) and np.isin(fp["X"], [0, 1]).all(), "Invalid fingerprint shape or bits.")
    atom_ptr, edge_ptr, edges = graph["atom_ptr"], graph["edge_ptr"], graph["edge_index"]
    require(len(atom_ptr) == len(drugs) + 1 and len(edge_ptr) == len(drugs) + 1, "Invalid graph pointers.")
    for i in range(len(drugs)):
        edge = edges[:, edge_ptr[i]:edge_ptr[i + 1]]
        require(((edge >= atom_ptr[i]) & (edge < atom_ptr[i + 1])).all(), "Graph has cross-molecule edges.")
        require(edge.shape[1] % 2 == 0, "Graph does not have bidirectional bonds.")
    matched = read_ids_csv(out / "matched_heldout_pairs.csv")
    expected_pairs = groups["test"][["cell_id", "drug_id"]].merge(
        external.loc[external["evaluation_group"].eq("heldout_shared_cells"), ["cell_id", "drug_id"]],
        on=["cell_id", "drug_id"], validate="one_to_one")
    require(len(matched) == len(expected_pairs)
            and set(map(tuple, matched[["cell_id", "drug_id"]].to_numpy())) == set(map(tuple, expected_pairs.to_numpy())),
            "Matched heldout panel is not the exact pair intersection.")
    return {"passed": True, "manifest_sha256": sha256(manifest_path),
            "verified_file_hashes": len(manifest["output_sha256"]) if check_hashes else 0,
            "cell_overlap_between_development_splits": 0,
            "training_fit_reproduced": True, "expression_shape": list(x.shape),
            "max_abs_expression_difference": float(np.abs(x - reproduced).max()),
            "fingerprint_shape": list(fp["X"].shape), "matched_heldout_pairs": len(matched),
            "split_cells": {k: len(v) for k, v in sets.items()}}

# %% Build a frozen release, preserving existing outputs
def run_pipeline(data_dir="data", audit_dir="audit_outputs", output_dir="shared_data_v1"):
    data_dir, audit_dir, output_dir = map(Path, [data_dir, audit_dir, output_dir])
    if output_dir.exists():
        raise FileExistsError(f"Build destination exists: {output_dir}. Use verify to check an existing bundle.")
    split, gdsc, external, audit_manifest = load_audit(data_dir, audit_dir)
    cells, drugs = make_registries(split, gdsc, external)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="shared_data_build_", dir=output_dir.parent) as temporary:
        out = Path(temporary)
        print("Preserving the audit's cell-line IDs:", split["split"].value_counts().to_dict(), flush=True)
        for label in gdsc:
            gdsc[label] = annotate_responses(gdsc[label], "GDSC2", label, data_dir, cells, drugs)
            write_csv(gdsc[label], out / f"GDSC2_{label}.csv")
            write_csv(split.loc[split["split"].eq(label), ["cell_id"]], out / f"{label}_cell_ids.csv")
        external = annotate_responses(external, "CTRPv2", "external", data_dir, cells, drugs)
        write_csv(external, out / "CTRPv2_external_groups.csv")
        for group in EXTERNAL_GROUPS:
            write_csv(external.loc[external["evaluation_group"].eq(group)], out / f"CTRPv2_{group}.csv")
        write_csv(split, out / "cell_line_split.csv")
        write_csv(cells, out / "cells.csv"); write_csv(drugs, out / "drugs.csv")
        print("Fitting expression preprocessing on unique training cells only.", flush=True)
        expression_info = prepare_expression(data_dir, cells, out)
        print("Caching fingerprints and graphs for", len(drugs), "identical molecules.", flush=True)
        schema = prepare_drug_inputs(drugs, out)
        coverage, matched = make_coverage(gdsc, external, drugs)
        write_csv(coverage, out / "per_drug_coverage.csv"); write_csv(matched, out / "matched_heldout_pairs.csv")
        rowsets = {**{"GDSC2_" + k: v for k, v in gdsc.items()},
                   **{"CTRPv2_" + g: external.loc[external["evaluation_group"].eq(g)] for g in EXTERNAL_GROUPS}}
        summary = pd.DataFrame([{"dataset": name, "cells": frame["cell_id"].nunique(), "drugs": frame["drug_id"].nunique(),
                                  "response_pairs": len(frame), "outside_dose_range": int(frame["is_outside_tested_range"].sum()),
                                  "unknown_dose_range": int(frame["dose_range_status"].eq("not_checkable").sum())}
                                 for name, frame in rowsets.items()])
        write_csv(summary, out / "split_summary.csv")
        provenance_dir = out / "audit_provenance"; provenance_dir.mkdir()
        # Preserve the audit's exclusions and planning tables without modifying the original files.
        for path in sorted(audit_dir.glob("*.csv")):
            if path.name not in {"GDSC2_train.csv", "GDSC2_validation.csv", "GDSC2_test.csv", "CTRPv2_external_groups.csv"}:
                shutil.copy2(path, provenance_dir / path.name)
        shutil.copy2(audit_dir / "audit_manifest.json", provenance_dir / "audit_manifest.json")
        input_paths = [data_dir / "CTRPv2" / "gene_expression.csv"]
        input_paths += [data_dir / s / f"{s}.csv" for s in ["GDSC2", "CTRPv2"]]
        input_paths += sorted(audit_dir.glob("*.csv")) + [audit_dir / "audit_manifest.json"]
        manifest = {"dataset_version": "v1", "record_id": RELEASE, "target": TARGET,
                    "response_unit": "ln(IC50 / 1 uM)", "lower_response_means": "more sensitive",
                    "endpoint_policy": "keep the audit's finite log-IC50 values; no clipping, label imputation, response-based outlier threshold or responder-only filtering",
                    "endpoint_limit": "finite fitted IC50 may extrapolate beyond tested doses; flags retained; nonfinite IC50s are excluded, so results concern the finite-target subset",
                    "split": {"unit": "Cellosaurus cell line", "seed": SEED,
                              "test_fraction": TEST_FRACTION, "validation_fraction_of_remaining": VALIDATION_FRACTION_OF_REMAINDER,
                              "expected_proportions": {"train": 0.68, "validation": 0.12, "test": 0.20},
                              "source": "verbatim audit cell_line_split.csv, verified against sorted-ID permutation"},
                    "expression": {"source": "CTRPv2 packaged common-source Salmon gene-level TPM",
                                   "base_transform": "log2(TPM + 1), once", "fitted_on": "unique GDSC2 training cell IDs only",
                                   "gene_selection": "top 5000 population variances after removing training-zero-variance genes; ties by gene name",
                                   "scaling": "training mean and population standard deviation; no clipping or batch correction",
                                   **expression_info},
                    "chemistry": schema, "model_training": "none; preprocessing and dataset export only",
                    "external_policy": "train and tune only on GDSC2; CTRPv2 labels do not fit preprocessing or select hyperparameters; all five groups kept distinct",
                    "refit_policy": "no train+validation refit in v1; validation_seen_cells remain separate",
                    "coverage_policy": "50 training cells and 30 evaluation cells are count-only reporting panels; no drugs dropped from training; matched panel requires 30 identical heldout cell-drug pairs",
                    "summary": summary.to_dict("records"), "matched_heldout_pairs": len(matched),
                    "coverage_panels": {c: int(coverage[c].sum()) for c in ["internal_count_panel", "matched_external_count_panel", "natural_external_count_panel"]},
                    "source_archives": audit_manifest["archives"],
                    "source_provenance": {"repository": "https://github.com/daisybio/preprocess_drp_data",
                                          "commit": "e494b3b38d08b6325f062e06fd72062fdeafc578",
                                          "expression_evidence": ["CTRP/README.md: same omics as CCLE", "CCLE/README.md: packaged gene-level Salmon TPMs"]},
                    "packages": {name: metadata.version(name) for name in ["numpy", "pandas", "rdkit"]},
                    "python": platform.python_version(),
                    "input_sha256": {str(p): sha256(p) for p in input_paths}}
        manifest["output_sha256"] = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        print("Checking the exported rows, training fit, shared molecule ordering, and graph indices.", flush=True)
        checks = verify_bundle(out)
        (out / "verification.json").write_text(json.dumps(checks, indent=2))
        require(not output_dir.exists(), "Output appeared during the build; refusing to overwrite it.")
        out.rename(output_dir)
    print(summary.to_string(index=False))
    print("Frozen release ready:", output_dir.resolve(), flush=True)
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Check the frozen bundle with NumPy and pandas.")
    verify.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    build = commands.add_parser("build", help="Build a separate bundle from the raw audit inputs.")
    build.add_argument("--data-dir", type=Path, required=True)
    build.add_argument("--audit-dir", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify_bundle(args.bundle), indent=2))
    else:
        run_pipeline(args.data_dir, args.audit_dir, args.output_dir)


if __name__ == "__main__":
    main()
