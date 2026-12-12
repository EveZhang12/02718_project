# Rebuild or verify the model data

Run the commands from the repository root. The model scripts read `data/shared_data_v1/`.

## 1. Set up preprocessing

Use Python 3.12.

```sh
python -m venv .venv/preprocessing
```

Activate the environment with `source .venv/preprocessing/bin/activate` on macOS or Linux, or `.\.venv\preprocessing\Scripts\Activate.ps1` in PowerShell. Then install the dependencies.

```sh
python -m pip install -r preprocessing/requirements.txt
python -m pip check
```

Use this environment to build and verify the data. Set up the separate [model environment](../docs/reproduction.md#set-up-the-model-environment) for training.

## 2. Get the data

**If you already have `shared_data_v1`**, copy the folder into `data/` so that `data/shared_data_v1/manifest.json` exists. Go to step 3.

**To build from source**, open the [audit notebook](GDSC2_CTRPv2_data_audit.ipynb) in Jupyter or VS Code, select the Python interpreter in `.venv/preprocessing`, and run all cells. Run the notebook from the repository root or `preprocessing/`. It downloads and checks the two [DrEval v46 archives](https://zenodo.org/records/21805736) (about 1.04 GB total) and saves the audit tables under `data/preprocessing_rebuild/`.

After the notebook finishes, build the bundle.

```sh
python preprocessing/shared_preprocessing.py build --data-dir data/preprocessing_rebuild/raw --audit-dir data/preprocessing_rebuild/audit_outputs --output-dir data/shared_data_v1
```

## 3. Verify the bundle

```sh
python preprocessing/shared_preprocessing.py verify
```

Look for `"passed": true`. The verifier checks file hashes, cell-line splits, and feature alignment, including training-only expression preprocessing. The original frozen bundle's manifest SHA-256 is `166622775ea5691313f4d1cf4581d489add7a8a55df2edc1acae149ac2064cb5`. See the [data overview](../docs/data.md) for the cohort definitions.

## Terminal and offline options

**Run the notebook from a terminal.** Use the preprocessing environment. In Windows PowerShell, run `$env:PYTHONUTF8 = "1"` before `jupyter-execute`.

```sh
python -m ipykernel install --sys-prefix --name cmu02718-preprocessing --display-name "CMU 02-718 preprocessing"
jupyter-execute --kernel_name=cmu02718-preprocessing --timeout=3600 preprocessing/GDSC2_CTRPv2_data_audit.ipynb
```

**Download the archives manually.** Put `GDSC2.zip` and `CTRPv2.zip` from the [pinned release](https://zenodo.org/records/21805736) into `data/preprocessing_rebuild/raw/archives/`. For an offline run, also save the [Zenodo record JSON](https://zenodo.org/api/records/21805736) as `data/preprocessing_rebuild/raw/zenodo_record_21805736.json`. Run the notebook to check the files and create the audit tables.

**Keep a separate rebuild.** The builder refuses to overwrite an existing output directory. Choose a new `--output-dir` and pass that same path to `verify --bundle`. The model scripts use `data/shared_data_v1/` by default.
