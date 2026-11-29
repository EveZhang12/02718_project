"""Focused scientific contracts for the compact English implementation."""
import unittest
import numpy as np
import torch
from scipy.stats import spearmanr
from drug_response.models import CenteredPairDesign,solve_ridge
from drug_response.statistics import weighted_spearman,regression_metrics,holm
from drug_response.train import initialize


class ScientificContracts(unittest.TestCase):
    def test_matrix_free_ridge_equals_dense_solution(self):
        rng=np.random.default_rng(718)
        e=rng.normal(size=(7,4));f=rng.normal(size=(5,3))
        ci=rng.integers(0,7,40);di=rng.integers(0,5,40);y=rng.normal(size=40)
        x=np.concatenate([e[ci],f[di]],axis=1);centered=x-x.mean(0)
        alpha=10.
        expected=np.linalg.solve(centered.T@centered+alpha*np.eye(7),centered.T@(y-y.mean()))
        actual,_=solve_ridge(CenteredPairDesign(e,f,ci,di),y,alpha)
        np.testing.assert_allclose(actual.coef,expected,atol=1e-9)
        np.testing.assert_allclose(actual.predict(e,f,ci,di),y.mean()+(x-x.mean(0))@expected,atol=1e-9)

    def test_bootstrap_ties_and_zero_weights(self):
        y=np.array([1,2,2,4]);p=np.array([3,1,1,4]);weights=np.array([[2,0,1,1],[0,2,1,1]])
        expected=[spearmanr(np.repeat(y,w),np.repeat(p,w)).statistic for w in weights]
        np.testing.assert_allclose(weighted_spearman(y,p,weights),expected)

    def test_neural_common_modules_share_untrained_initialization(self):
        mlp=initialize('model2',718);gnn=initialize('model3',718)
        for name in ['expression_encoder','prediction_head']:
            for a,b in zip(getattr(mlp,name).parameters(),getattr(gnn,name).parameters()):
                self.assertTrue(torch.equal(a,b))

    def test_undefined_correlations_and_family_size(self):
        self.assertIsNone(regression_metrics([1,2,3],[2,2,2])['spearman'])
        np.testing.assert_allclose(np.array(holm([.01,None,.04],4),float),[.04,np.nan,.12],equal_nan=True)


if __name__=='__main__':unittest.main()
