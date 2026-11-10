"""Integration checks with real frozen inputs, plus metric edge cases.

Run: python -m unittest discover -s model2/tests -v
No test/external labels are opened; temporary training runs stay inside runs/.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from model2.model.data import Model2Data
from model2.model.metrics import regression_metrics, per_drug_metrics
from model2.model.model import FingerprintExpressionMLP, ModelConfig
from model2.model.train import TrainConfig, fit, load_checkpoint, predict, seed_everything


REPO = Path(__file__).resolve().parents[1]


class Model2Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Model2Data()
        cls.train, cls.val = cls.data.development_rows()

    def test_forward_backward_real_inputs(self):
        seed_everything(718)
        model = FingerprintExpressionMLP()
        batch = self.data.batch(self.train.sample(n=16,random_state=718))
        prediction = model(batch["expression"],batch["fingerprints"])
        self.assertEqual(tuple(prediction.shape),(16,))
        torch.nn.functional.mse_loss(prediction,batch["y"]).backward()
        for branch in [model.expression_encoder,model.drug_encoder,model.prediction_head]:
            gradients = [p.grad for p in branch.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
            self.assertGreater(sum(g.abs().sum().item() for g in gradients),0)

    def test_registered_id_and_index_guards(self):
        rows = self.train.head(3).copy()
        rows.loc[rows.index[0],"cell_index"] = -1
        with self.assertRaisesRegex(ValueError,"cell_index"):
            self.data.batch(rows)
        rows = self.train.head(3).copy()
        rows["drug_index"] = rows.drug_index.astype(float)
        with self.assertRaisesRegex(ValueError,"drug_index"):
            self.data.batch(rows)
        rows = self.train.head(3).copy()
        rows.loc[rows.index[0],"cell_id"] = "CVCL_INVALID"
        with self.assertRaisesRegex(ValueError,"registry"):
            self.data.batch(rows)

    def test_prediction_is_label_free_and_preserves_row_order(self):
        seed_everything(718)
        model = FingerprintExpressionMLP()
        rows = self.val.sample(n=21,random_state=99).reset_index(drop=True)
        original = predict(model,self.data,rows,batch_size=8)
        changed = rows.assign(response=np.nan).sample(frac=1,random_state=19)
        reordered = predict(model,self.data,changed,batch_size=8).set_index("pair_id")
        np.testing.assert_allclose(original.prediction,reordered.loc[original.pair_id].prediction,rtol=1e-5,atol=1e-6)
        no_label = predict(model,self.data,rows.drop(columns="response"),batch_size=8)
        np.testing.assert_array_equal(original.prediction,no_label.prediction)
        self.assertEqual(original.pair_id.tolist(),rows.pair_id.tolist())

    def test_metrics_undefined_and_finite_rules(self):
        self.assertEqual(regression_metrics([1,2,3],[1,2,3])["spearman"],1.0)
        self.assertEqual(regression_metrics([1,2,3],[1,2,3])["rmse"],0.0)
        self.assertIsNone(regression_metrics([1,1,1],[1,2,3])["spearman"])
        self.assertEqual(regression_metrics([1,2,3],[1,1,1])["spearman_undefined_reason"],"constant_prediction")
        self.assertIsNone(regression_metrics([1,2],[2,1])["spearman"])
        with self.assertRaises(ValueError):
            regression_metrics([1,np.inf],[1,2])
        rows = self.train.head(10)
        scores = per_drug_metrics(rows,np.zeros(len(rows)))
        self.assertTrue(scores.spearman.isna().all())
        self.assertEqual(int(scores.n.sum()),len(rows))

    def test_deterministic_training_checkpoint_and_no_evaluation_labels(self):
        runs = REPO/"runs"
        runs.mkdir(exist_ok=True)
        original_rows = self.data.shared.rows

        def only_development(split,*args,**kwargs):
            if split not in {"train","validation"}:
                raise AssertionError(f"Training opened {split} labels")
            return original_rows(split,*args,**kwargs)

        with tempfile.TemporaryDirectory(prefix="model2_tests_",dir=runs) as folder:
            first_path, second_path = Path(folder)/"first",Path(folder)/"second"
            config = TrainConfig(epochs=2,train_limit=64,validation_limit=32)
            # Full default architecture, real responses, and validation checkpoint selection.
            with patch.object(self.data.shared,"rows",side_effect=only_development):
                first = fit(self.data,first_path,config)
                second = fit(self.data,second_path,config)
            self.assertEqual(first["history"],second["history"])
            self.assertEqual(first["validation_metrics"],second["validation_metrics"])
            self.assertTrue(first["checkpoint_roundtrip"])
            self.assertTrue(all(first["first_step_parameters_changed"].values()))
            restored = load_checkpoint(first_path/"best.pt",self.data)
            self.assertEqual(restored.config,ModelConfig())
            with self.assertRaises(FileExistsError):
                fit(self.data,first_path,config)
            with patch("model2.model.train.feature_signature",return_value={"wrong":"registry"}):
                with self.assertRaisesRegex(ValueError,"differ"):
                    load_checkpoint(first_path/"best.pt",self.data)


if __name__ == "__main__":
    unittest.main()
