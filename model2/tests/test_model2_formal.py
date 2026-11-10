"""Checks for formal training: shared feature indexing, early stopping, and paired cell-line statistics."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import spearmanr

from model2.model.data import Model2Data
from model2.model.evaluate import weighted_spearman
from model2.model.model import ModelConfig
from model2.model.train import fit,TrainConfig


class FormalTrainingChecks(unittest.TestCase):
    def test_weighted_spearman_matches_explicit_repeated_cells(self):
        """Include tied values, cells absent from a resample, and cells sampled more than once."""
        y=np.array([1.,2.,2.,4.,5.]);p=np.array([4.,2.,2.,3.,1.])
        weights=np.random.default_rng(718).multinomial(5,np.full(5,.2),size=60)
        actual=weighted_spearman(y,p,weights)
        for i,w in enumerate(weights):
            idx=np.repeat(np.arange(5),w)
            if len(np.unique(y[idx]))<2 or len(np.unique(p[idx]))<2:
                self.assertTrue(np.isnan(actual[i]))
            else:
                self.assertAlmostEqual(actual[i],spearmanr(y[idx],p[idx]).statistic,places=12)

    def test_indexed_inputs_equal_existing_loader(self):
        data=Model2Data()
        rows=data.shared.rows("train").sample(n=23,random_state=718)
        ci,di,y=data.indexed_tensors(rows)
        batch=data.batch(rows)
        np.testing.assert_array_equal(data.shared.expression[ci.numpy()],batch["expression"].numpy())
        np.testing.assert_array_equal(data.shared.fingerprints[di.numpy()],batch["fingerprints"].numpy())
        np.testing.assert_array_equal(y.numpy(),batch["y"].numpy())

    def test_early_stopping_retains_validation_selected_model(self):
        data=Model2Data()
        config=TrainConfig(epochs=5,patience=1,min_delta=1e6,train_limit=32,validation_limit=16)
        runs=Path(__file__).resolve().parents[1]/"runs"
        with tempfile.TemporaryDirectory(prefix="formal_tests_",dir=runs) as temporary:
            original=data.shared.rows
            def development_only(split,*args,**kwargs):
                self.assertIn(split,{"train","validation"})
                return original(split,*args,**kwargs)
            with patch.object(data.shared,"rows",side_effect=development_only):
                result=fit(data,Path(temporary)/"early",config,ModelConfig(),smoke=False)
            self.assertEqual(result["epochs_completed"],2)
            self.assertEqual(result["selected_epoch"],1)
            self.assertTrue(result["stopped_early"])
            self.assertEqual(result["optimizer_updates"],2)


if __name__=="__main__":
    unittest.main()
