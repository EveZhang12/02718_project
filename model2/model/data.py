"""Model input adapter: reuse the team's frozen data without refitting features."""
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "data"))
from load_shared_data import SharedData


class Model2Data:
    def __init__(self, root=REPO / "data/shared_data_v1"):
        self.shared = SharedData(root)  # hashes + feature ID order checked by team code
        if not np.isfinite(self.shared.expression).all() or not np.isin(self.shared.fingerprints, [0, 1]).all():
            raise ValueError("Invalid cached inputs; run scripts/validate_gdsc2.py.")

    def development_rows(self):
        """Only train/validation are opened in training. Never open test/external labels here."""
        train, validation = self.shared.rows("train"), self.shared.rows("validation")
        for label, rows in [("train", train), ("validation", validation)]:
            expected = set(self.shared.cells.loc[self.shared.cells.split.eq(label), "cell_id"])
            if (set(rows.cell_id) != expected or not rows.split.eq(label).all()
                    or not rows.screen.eq("GDSC2").all()
                    or rows.duplicated(["cell_id", "drug_id"]).any()
                    or not np.isfinite(rows.response).all()):
                raise ValueError(f"Invalid frozen {label} rows")
        if set(train.cell_id) & set(validation.cell_id):
            raise ValueError("Cell leakage between train and validation")
        if not set(validation.drug_id) <= set(train.drug_id):
            raise ValueError("This run requires the frozen cell-line holdout, with seen drugs")
        return train, validation

    def batch(self, rows, device="cpu", include_target=True):
        # Avoid silently truncating float indices or allowing NumPy negative indexing.
        for col, limit in [("cell_index", len(self.shared.cells)), ("drug_index", len(self.shared.drugs))]:
            values = rows[col].to_numpy()
            if values.dtype.kind not in "iu" or not ((values >= 0) & (values < limit)).all():
                raise ValueError(f"Invalid {col}")
        query = rows.copy()
        if "pair_id" not in query:
            query["pair_id"] = query.cell_id + "|" + query.drug_id
        # Team inputs() expects y. Inference must never read supplied labels.
        if not include_target:
            query["response"] = 0.0
        batch = self.shared.inputs(query)
        if include_target and not np.isfinite(batch["y"]).all():
            raise ValueError("Nonfinite regression targets")
        result = {k: torch.as_tensor(batch[k], dtype=torch.float32, device=device)
                  for k in ["expression", "fingerprints"]}
        if include_target:
            result["y"] = torch.as_tensor(batch["y"], dtype=torch.float32, device=device)
        return result

    def indexed_tensors(self, rows):
        """Use index tensors to access shared features without duplicating expression per response row."""
        ci, di = rows.cell_index.to_numpy(), rows.drug_index.to_numpy()
        for name, values, limit in [("cell_index",ci,len(self.shared.cells)),
                                     ("drug_index",di,len(self.shared.drugs))]:
            if values.dtype.kind not in "iu" or not ((values>=0)&(values<limit)).all():
                raise ValueError(f"Invalid feature index: {name}")
        if (not np.array_equal(self.shared.cells.cell_id.to_numpy()[ci], rows.cell_id)
                or not np.array_equal(self.shared.drugs.drug_id.to_numpy()[di],rows.drug_id)
                or not np.isfinite(rows.response).all()):
            raise ValueError("Cell/drug feature indices do not match their identities or targets")
        return (torch.as_tensor(ci.copy(),dtype=torch.long),
                torch.as_tensor(di.copy(),dtype=torch.long),
                torch.as_tensor(rows.response.to_numpy(dtype=np.float32),dtype=torch.float32))

