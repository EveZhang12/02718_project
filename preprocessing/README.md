# Frozen data preprocessing

The [original cohort audit](GDSC2_CTRPv2_data_audit.ipynb) records how we matched cell identities and drug structures, filtered response rows, and assigned the cell-line splits. The [preprocessing script](shared_preprocessing.py) consumes those audit tables and creates the response tables, expression features, fingerprints, and graphs used by the models. The [data overview](../docs/data.md) describes the resulting cohorts.

## Verify the team's package

Put the team's existing bundle at `data/shared_data_v1/`. Run this from the repository root with NumPy and pandas installed.

```sh
python preprocessing/shared_preprocessing.py verify
```

The verifier checks every output hash in the manifest, the seeded split, feature-to-ID alignment, the external cohorts, and the exact matched-pair intersection. It refits gene selection and scaling using the 427 GDSC2 training cell profiles and compares the result with the stored feature matrix. The frozen bundle used for the reports verifies 40 hashes, with zero cell overlap between GDSC2 splits and zero difference in the stored and reproduced expression matrix in the original NumPy environment. Its manifest has SHA-256 `166622775ea5691313f4d1cf4581d489add7a8a55df2edc1acae149ac2064cb5`.

## Rebuild from the pinned source

1. Create a separate Python 3.12 environment and install [requirements.txt](requirements.txt). The frozen manifest records Python 3.12.14 and the NumPy, pandas, and RDKit versions used for the original build.
2. Open the audit notebook in Jupyter or VS Code with that environment selected and run all cells. It downloads the two [DrEval v46 archives](https://zenodo.org/records/21805736), about 1.04 GB combined, verifies their published checksums, and writes the extracted inputs and audit tables under `data/preprocessing_rebuild/`.
3. From the repository root, build into a fresh directory and verify it.

```sh
python preprocessing/shared_preprocessing.py build --data-dir data/preprocessing_rebuild/raw --audit-dir data/preprocessing_rebuild/audit_outputs --output-dir data/preprocessing_rebuild/shared_data_v1
python preprocessing/shared_preprocessing.py verify --bundle data/preprocessing_rebuild/shared_data_v1
```

Keep the team's frozen package at `data/shared_data_v1/` when reproducing the model reports. The build writes provenance and hashes for its own output, and the notebook's earlier audit counts describe the pre-model screening step. Use the frozen package's `split_summary.csv` for the final cohort counts.
