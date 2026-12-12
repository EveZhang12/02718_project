# Rebuild or verify the model data

The cohort audit matches cell and compound identities, checks response units, and fixes the cell-line split. The builder generates the response tables and model features from the audit. [Audit notebook](GDSC2_CTRPv2_data_audit.ipynb) · [Builder and verifier](shared_preprocessing.py) · [Data overview](../docs/data.md)

## Set up the preprocessing environment

From the repository root, use Python 3.12 and create a dedicated environment.

```sh
python --version
python -m venv .venv/preprocessing
```

Activate it with `source .venv/preprocessing/bin/activate` on macOS or Linux, or `.\.venv\preprocessing\Scripts\Activate.ps1` in PowerShell. Install the pinned dependencies in the active environment.

```sh
python -m pip install -r preprocessing/requirements.txt
python -m pip check
```

Use this environment for the notebook, build, and verification. The original frozen bundle records Python 3.12.14 and the NumPy, pandas, and RDKit versions in its manifest. The [model environment](../docs/reproduction.md#set-up-the-model-environment) uses a different NumPy pin.

## Verify an existing bundle

If you have the team's frozen bundle, place its contents at `data/shared_data_v1/` so the manifest is at `data/shared_data_v1/manifest.json`. From the repository root, run:

```sh
python preprocessing/shared_preprocessing.py verify
```

The verifier checks the recorded output hashes, fixed cell-line split, feature alignment, external cohorts, and exact matched-pair intersection. It also repeats expression feature selection and scaling using the 427 training cells. The original bundle verifies 40 hashes. Its manifest SHA-256 is `166622775ea5691313f4d1cf4581d489add7a8a55df2edc1acae149ac2064cb5`.

## Rebuild in a clean checkout

1. Register and run the audit notebook in the preprocessing environment. The terminal route leaves the checked-in notebook intact. Set UTF-8 mode before launching the notebook runner with `$env:PYTHONUTF8 = "1"` in PowerShell or `export PYTHONUTF8=1` in bash or zsh.

   ```sh
   python -m ipykernel install --sys-prefix --name cmu02718-preprocessing --display-name "CMU 02-718 preprocessing"
   jupyter-execute --kernel_name=cmu02718-preprocessing --timeout=3600 preprocessing/GDSC2_CTRPv2_data_audit.ipynb
   ```

   In Jupyter or VS Code, select the `CMU 02-718 preprocessing` kernel or the Python interpreter in `.venv/preprocessing` and run all cells. Start the notebook from the repository root or its `preprocessing/` directory.

   The audit downloads about 1.04 GB from the pinned [DrEval v46 release](https://zenodo.org/records/21805736), verifies the archive checksums, and writes files under `data/preprocessing_rebuild/`. If the ZIP download fails, put `GDSC2.zip` and `CTRPv2.zip` from that release in `data/preprocessing_rebuild/raw/archives/`. For offline execution also place the [Zenodo record JSON](https://zenodo.org/api/records/21805736) at `data/preprocessing_rebuild/raw/zenodo_record_21805736.json`. The audit uses the same published checksum checks with local copies.

2. Build directly into the model scripts' default directory, then verify it.

   ```sh
   python preprocessing/shared_preprocessing.py build --data-dir data/preprocessing_rebuild/raw --audit-dir data/preprocessing_rebuild/audit_outputs --output-dir data/shared_data_v1
   python preprocessing/shared_preprocessing.py verify
   ```

   The builder refuses to overwrite any existing output directory. To keep a separate rebuild, use a new `--output-dir`, then pass the same path to `verify --bundle`. The model scripts use `data/shared_data_v1/`. A separate rebuild has its own provenance and manifest. Use the bundle's `split_summary.csv` for the final cohort counts.
