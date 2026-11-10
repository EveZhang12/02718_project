"""Model 3 checks: graph formula, batch isolation, node-order invariance, edge features, and label isolation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from model2.model import ExpressionEncoder, PredictionHead, FingerprintExpressionMLP
from model2.train import seed_everything, TrainConfig
from model3.data import Model3Data, GraphBatch
from model3.model import GINELayer, GraphExpressionModel, ModelConfig
from model3.train import fit, initialize_model, load_checkpoint, predict
from model3.evaluate import align_reference, holm_correction, paired_contrast

ROOT = Path(__file__).resolve().parents[2]


class GraphChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed_everything(718, 4)
        cls.data = Model3Data()

    def test_gine_formula_and_edge_features(self):
        layer = GINELayer(1, 1)
        layer.update = nn.Identity()
        with torch.no_grad():
            layer.edge_projection.weight.fill_(2.)
            layer.edge_projection.bias.zero_()
            layer.epsilon.fill_(.5)
        x = torch.tensor([[1.], [3.]])
        edges = torch.tensor([[0, 1], [1, 0]])
        actual = layer(x, edges, torch.tensor([[.5], [1.]]))
        # Node 0: 1.5*1+(3+2*1)=6.5; node 1: 1.5*3+(1+2*0.5)=6.5.
        torch.testing.assert_close(actual, torch.tensor([[6.5], [6.5]]))
        self.assertFalse(torch.equal(actual, layer(x, edges, torch.zeros(2, 1))))
        no_edges = layer(x, torch.empty(2, 0, dtype=torch.long), torch.empty(0, 1))
        torch.testing.assert_close(no_edges, 1.5*x)

    def test_batch_has_no_cross_molecule_edges_and_preserves_order(self):
        graph = self.data.pack_graphs(np.array([7, 2, 7]))
        self.assertEqual(graph.graph_count, 2)
        self.assertTrue(torch.equal(graph.row_graph, torch.tensor([1, 0, 1])))
        self.assertTrue(torch.equal(graph.node_graph[graph.edge_index[0]], graph.node_graph[graph.edge_index[1]]))
        encoder = GraphExpressionModel().eval().drug_encoder
        with torch.no_grad():
            together = encoder(graph)
            for i, drug in enumerate([7, 2, 7]):
                alone = encoder(self.data.pack_graphs(np.array([drug])))
                torch.testing.assert_close(together[i], alone[0], atol=1e-6, rtol=1e-5)
        for bad in [np.array([-1]), np.array([246]), np.array([1.2]), np.array([], dtype=int)]:
            with self.assertRaises(ValueError):
                self.data.pack_graphs(bad)

    def test_node_permutation_keeps_graph_prediction(self):
        model = GraphExpressionModel().eval()
        graph = self.data.pack_graphs(np.array([7]))
        permutation = torch.randperm(len(graph.x))
        inverse = torch.argsort(permutation)
        permuted = GraphBatch(graph.x[permutation], inverse[graph.edge_index], graph.edge_attr,
                              graph.node_graph[permutation], graph.row_graph, graph.graph_count)
        expression = self.data.expression[:1]
        with torch.no_grad():
            torch.testing.assert_close(model(expression, graph), model(expression, permuted), atol=1e-6, rtol=1e-5)

    def test_shared_architectures_and_untrained_initialization(self):
        seed_everything(718, 4)
        baseline = FingerprintExpressionMLP()
        model = initialize_model(ModelConfig(), 718)
        self.assertIsInstance(model.expression_encoder, ExpressionEncoder)
        self.assertIsInstance(model.prediction_head, PredictionHead)
        for name in ["expression_encoder", "prediction_head"]:
            for key, value in getattr(baseline, name).state_dict().items():
                torch.testing.assert_close(value, getattr(model, name).state_dict()[key], rtol=0, atol=0)

    def test_fit_early_stop_reload_and_no_test_labels(self):
        original = self.data.shared.rows

        def development_only(split, *args, **kwargs):
            self.assertIn(split, {"train", "validation"})
            return original(split, *args, **kwargs)

        (ROOT / "runs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="model3_test_", dir=ROOT / "runs") as folder:
            config = TrainConfig(epochs=3, batch_size=16, threads=4, train_limit=32, validation_limit=16,
                                 patience=1, min_delta=1e6)
            with patch.object(self.data.shared, "rows", side_effect=development_only):
                result = fit(self.data, Path(folder) / "trial", config, smoke=True)
            self.assertEqual(result["epochs_completed"], 2)
            self.assertEqual(result["selected_epoch"], 1)
            self.assertTrue(all(result["first_step_parameters_changed"].values()))
            self.assertTrue(result["checkpoint_roundtrip"])
            model = load_checkpoint(Path(folder) / "trial/best.pt", self.data)
            rows = original("validation").sample(n=7, random_state=718).reset_index(drop=True)
            a = predict(model, self.data, rows)
            b = predict(model, self.data, rows.drop(columns="response"))
            np.testing.assert_array_equal(a.prediction, b.prediction)
            self.assertTrue(a.pair_id.equals(rows.pair_id))
            expression, graph, _ = self.data.graph_batch(rows)
            with torch.no_grad():
                np.testing.assert_allclose(a.prediction, model(expression, graph), rtol=1e-5, atol=1e-6)

    def test_reference_alignment_uses_identity_and_rejects_wrong_targets(self):
        rows = self.data.shared.rows("validation").head(4).reset_index(drop=True)
        reference = rows[["pair_id", "cell_id", "drug_id", "response"]].copy()
        reference["prediction"] = np.arange(4.)
        reference = reference.rename(columns={"pair_id": "pair_id", "cell_id": "cell_id", "drug_id": "drug_id",
                                              "response": "observed_log_ic50", "prediction": "predicted_log_ic50"})
        np.testing.assert_array_equal(align_reference(rows, reference.iloc[::-1]), np.arange(4.))
        reference.loc[0, "observed_log_ic50"] += 1
        with self.assertRaises(ValueError):
            align_reference(rows, reference)

    def test_holm_keeps_prespecified_family_and_undefined_results(self):
        actual = holm_correction([.001, .02, None, .2, 1., None], 6)
        self.assertEqual(actual, [.006, .1, None, .8, 1., None])

    def test_paired_correlation_difference_bootstrap(self):
        import pandas as pd
        frame = pd.DataFrame({"cell_id": [f"c{i}" for i in range(10)], "drug_id": ["d"]*10,
                              "response": np.arange(10.), "model3": np.arange(10.), "model2": -np.arange(10.)})
        _, result = paired_contrast(frame, {"d"}, "model3", "model2", replicates=40)
        np.testing.assert_allclose(result["spearman_difference_ci95"], [2., 2.], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
