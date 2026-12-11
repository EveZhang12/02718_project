# Data overview

Each response row describes one cell line treated with one drug. The target is the measured log IC50. Gene-expression features are stored once per cell line, and molecular features are stored once per drug.

## Source and local setup

After preprocessing, we use a selected cohort of 629 cell lines, 246 drugs, and 51,446 measured cell-drug pairs from GDSC2, together with selected CTRPv2 responses for external evaluation. The team's existing shared_data_v1 package contains these response tables, fixed splits, features, and source records. These counts describe the selected cohort.

Place the complete package at `data/shared_data_v1/`. The data directory is excluded from Git; the exploration script, this guide, and the small summary outputs are included in the repository.

The study uses GDSC2 for model development and CTRPv2 for external evaluation. Both processed archives come from DrEval v46, and both cohorts use the baseline Salmon TPM matrix distributed with CTRPv2. [GDSC resource](https://pubmed.ncbi.nlm.nih.gov/27397505/) · [CTRPv2 resource](https://pubmed.ncbi.nlm.nih.gov/26482930/) · [DrEval v46 data release](https://zenodo.org/records/21805736)

The [preprocessing guide](../preprocessing/README.md) links the source audit, build script, and verification command for the frozen package.

## Cohort selection and split

The audit matches cell lines by Cellosaurus accession and compounds by exact canonical isomeric SMILES. The selected study cohort requires common baseline expression coverage, a valid structure, and a finite CurveCurator log IC50. All rows from unresolved duplicate cell–drug pairs are quarantined. The resulting GDSC2 cell IDs are sorted and permuted with seed 718. The first 20% are reserved for test, then 15% of the remaining cells are assigned to validation. Each count is rounded up, and all responses for a cell follow its assignment. CTRPv2 scoring uses drugs represented in GDSC2 training.

## Model development and primary evaluation tables

| Dataset or group | Cell lines | Drugs | Response pairs | Purpose |
|---|---:|---:|---:|---|
| GDSC2 train | 427 | 246 | 35,095 | Fit models and feature preprocessing |
| GDSC2 validation | 76 | 242 | 6,183 | Select settings and training checkpoints |
| GDSC2 test | 126 | 244 | 10,168 | Evaluate on held-out cells |
| CTRPv2 held-out shared cells | 116 | 87 | 5,759 | Independent responses for GDSC2 test cells |
| CTRPv2 naturally new cells | 256 | 87 | 12,153 | Cells absent from the available GDSC2 source table |

The selected GDSC2 cohort has 629 distinct cells, 246 drugs, and 51,446 response pairs. The matrix is incomplete: not every cell has a response for every drug.

These counts describe the selected tables used for model development and primary evaluation. Later per-drug evaluation uses minimum sample counts, so its scored drug panels are smaller.

The regression target is continuous. Finite IC50 estimates outside the tested dose range are retained and flagged. These flags cover 11,424 training responses (32.6%), 2,077 validation responses (33.6%), 3,328 GDSC2 test responses (32.7%), 570 held-out shared CTRPv2 responses (9.9%), and 1,171 naturally new CTRPv2 responses (9.6%). The estimates can therefore reflect extrapolation beyond measured doses, including in the held-out panels. Counts are recorded in the frozen package's `split_summary.csv`.

## Important columns

| Column | Meaning |
|---|---|
| `pair_id` | Identifier for the response record |
| `cell_id` | Stable cell-line identifier |
| `drug_id` | Stable molecular identifier |
| `cell_index` | Zero-based row index into the expression matrix |
| `drug_index` | Zero-based row index into the molecular feature registry |
| `response` | Prediction target: ln(IC50 / 1 micromolar) |
| `is_outside_tested_range` | Whether the fitted IC50 is outside the tested concentration range |

The response is already on the natural-log scale. Lower values indicate greater sensitivity. Negative log IC50 values are valid; they correspond to IC50 below one micromolar.

## Feature files

| File | Contents |
|---|---|
| `expression_features.npz` | Standardized expression matrix: 886 cells by 5,000 genes |
| `expression_log2_tpm_all_genes.npz` | Common expression source after log2(TPM + 1): 886 cells by 42,209 genes |
| `expression_preprocessor.npz` | Saved training means, scales, and selected-gene information |
| `drug_fingerprints.npz` | Morgan fingerprints: 246 drugs by 2,048 bits |
| `drug_graphs.npz` | Molecular graphs with 53 atom features and 14 bond features |
| `cells.csv` and `drugs.csv` | Registries defining the feature row order |
| `manifest.json` | Source records and preprocessing settings |

The 886 expression rows cover both screens, including additional cells beyond the primary evaluation groups. Only the 427 GDSC2 training cells were used to select the 5,000 genes and fit scaling. The supplied matrices are already processed; this exploration step reads them without fitting another transformation.

For a response row with `cell_index = i` and `drug_index = j`, the model retrieves expression row `i`, fingerprint row or molecular graph `j`, and the row's `response` as its target. This is how all four models can use the same samples.
