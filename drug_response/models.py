"""Numerically preserved ridge, fingerprint MLP and bond-aware GINE architectures."""
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from scipy.sparse.linalg import LinearOperator, lsmr

@dataclass(frozen=True)
class FingerprintConfig:
    expression_dim: int = 5000
    fingerprint_dim: int = 2048
    encoder_hidden: int = 256
    embedding_dim: int = 128
    head_hidden: int = 128
    dropout: float = 0.1

    def __post_init__(self):
        if min(self.expression_dim, self.fingerprint_dim, self.encoder_hidden, self.embedding_dim, self.head_hidden) <= 0 or not 0 <= self.dropout < 1:
            raise ValueError('Dimensions must be positive and dropout must be in [0, 1).')

    def to_dict(self):
        return asdict(self)

class ExpressionEncoder(nn.Sequential):

    def __init__(self, config):
        super().__init__(nn.Linear(config.expression_dim, config.encoder_hidden), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.encoder_hidden, config.embedding_dim), nn.ReLU())

class PredictionHead(nn.Sequential):

    def __init__(self, config):
        super().__init__(nn.Linear(2 * config.embedding_dim, config.head_hidden), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.head_hidden, 1))

class FingerprintExpressionMLP(nn.Module):

    def __init__(self, config=FingerprintConfig()):
        super().__init__()
        self.config = config
        self.expression_encoder = ExpressionEncoder(config)
        self.drug_encoder = nn.Sequential(nn.Linear(config.fingerprint_dim, config.encoder_hidden), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.encoder_hidden, config.embedding_dim), nn.ReLU())
        self.prediction_head = PredictionHead(config)

    def forward(self, expression, fingerprints):
        cell = self.expression_encoder(expression)
        drug = self.drug_encoder(fingerprints)
        return self.prediction_head(torch.cat([cell, drug], dim=-1)).squeeze(-1)

@dataclass(frozen=True)
class GraphConfig:
    expression_dim: int = 5000
    atom_dim: int = 53
    bond_dim: int = 14
    graph_hidden: int = 64
    graph_layers: int = 3
    encoder_hidden: int = 256
    embedding_dim: int = 128
    head_hidden: int = 128
    dropout: float = 0.1

    def __post_init__(self):
        if min(self.expression_dim, self.atom_dim, self.bond_dim, self.graph_hidden, self.graph_layers, self.encoder_hidden, self.embedding_dim, self.head_hidden) < 1:
            raise ValueError('Network dimensions and graph depth must be positive.')
        if not 0 <= self.dropout < 1:
            raise ValueError('Dropout must be in [0, 1).')

    def to_dict(self):
        return asdict(self)

class GINELayer(nn.Module):
    """h'_i = MLP((1+ε)h_i + Σ_j ReLU(h_j + W_e e_ji))。"""

    def __init__(self, hidden, bond_dim):
        super().__init__()
        self.epsilon = nn.Parameter(torch.zeros(1))
        self.edge_projection = nn.Linear(bond_dim, hidden)
        self.update = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden))

    def forward(self, x, edge_index, edge_attr):
        source, target = edge_index
        messages = torch.relu(x[source] + self.edge_projection(edge_attr))
        neighbors = torch.zeros_like(x).index_add_(0, target, messages)
        return self.update((1 + self.epsilon) * x + neighbors)

class MolecularGraphEncoder(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.node_projection = nn.Linear(config.atom_dim, config.graph_hidden)
        self.layers = nn.ModuleList([GINELayer(config.graph_hidden, config.bond_dim) for _ in range(config.graph_layers)])
        self.readout = nn.Sequential(nn.Linear(config.graph_hidden, config.encoder_hidden), nn.ReLU(), nn.Dropout(config.dropout), nn.Linear(config.encoder_hidden, config.embedding_dim), nn.ReLU())

    def pool(self, graph):
        x = torch.relu(self.node_projection(graph.x))
        for layer in self.layers:
            x = torch.relu(layer(x, graph.edge_index, graph.edge_attr))
        sums = x.new_zeros((graph.graph_count, x.shape[1])).index_add_(0, graph.node_graph, x)
        counts = torch.bincount(graph.node_graph, minlength=graph.graph_count).to(x.dtype)
        return sums / counts[:, None]

    def forward(self, graph):
        return self.readout(self.pool(graph)[graph.row_graph])

class GraphExpressionModel(nn.Module):

    def __init__(self, config=GraphConfig()):
        super().__init__()
        self.config = config
        self.expression_encoder = ExpressionEncoder(config)
        self.drug_encoder = MolecularGraphEncoder(config)
        self.prediction_head = PredictionHead(config)

    def forward(self, expression, graph):
        cell = self.expression_encoder(expression)
        drug = self.drug_encoder(graph)
        return self.prediction_head(torch.cat([cell, drug], dim=-1)).squeeze(-1)

"""Matrix-free ridge regression on paired cell and drug features.

Objective: sum((y - intercept - X @ coef)**2) + alpha * sum(coef**2).
The intercept is unpenalized. Shared feature matrices are never expanded per pair.
See https://docs.scipy.org/doc/scipy-1.14.1/reference/generated/scipy.sparse.linalg.lsmr.html
"""

class CenteredPairDesign(LinearOperator):
    """Exactly represent the centered concatenated design without materializing it."""

    def __init__(self, expression, fingerprints, cell_indices, drug_indices):
        self.expression = np.asarray(expression, dtype=np.float64)
        self.fingerprints = np.asarray(fingerprints, dtype=np.float64)
        self.ci, self.di = (np.asarray(cell_indices), np.asarray(drug_indices))
        if self.ci.ndim != 1 or self.ci.shape != self.di.shape or (not len(self.ci)) or (self.ci.dtype.kind not in 'iu') or (self.di.dtype.kind not in 'iu') or (not ((self.ci >= 0) & (self.ci < len(self.expression))).all()) or (not ((self.di >= 0) & (self.di < len(self.fingerprints))).all()) or (not np.isfinite(self.expression).all()) or (not np.isfinite(self.fingerprints).all()):
            raise ValueError('Expected finite features and valid integer cell/drug indices.')
        self.expression_dim = self.expression.shape[1]
        n = len(self.ci)
        self.mean = np.r_[np.bincount(self.ci, minlength=len(self.expression)) @ self.expression / n, np.bincount(self.di, minlength=len(self.fingerprints)) @ self.fingerprints / n]
        super().__init__(dtype=np.dtype('float64'), shape=(n, len(self.mean)))

    def _matvec(self, vector):
        vector = np.asarray(vector).reshape(-1)
        cell = self.expression @ vector[:self.expression_dim]
        drug = self.fingerprints @ vector[self.expression_dim:]
        return cell[self.ci] + drug[self.di] - self.mean @ vector

    def _rmatvec(self, vector):
        vector = np.asarray(vector).reshape(-1)
        cell_weights = np.bincount(self.ci, weights=vector, minlength=len(self.expression))
        drug_weights = np.bincount(self.di, weights=vector, minlength=len(self.fingerprints))
        return np.r_[self.expression.T @ cell_weights, self.fingerprints.T @ drug_weights] - vector.sum() * self.mean

@dataclass
class RidgeModel:
    coef: np.ndarray
    intercept: float
    alpha: float
    expression_dim: int

    def predict(self, expression, fingerprints, cell_indices, drug_indices):
        cell = np.asarray(expression, dtype=np.float64) @ self.coef[:self.expression_dim]
        drug = np.asarray(fingerprints, dtype=np.float64) @ self.coef[self.expression_dim:]
        return cell[np.asarray(cell_indices)] + drug[np.asarray(drug_indices)] + self.intercept

def solve_ridge(design, target, alpha, tolerance=1e-09, max_iterations=3000):
    target = np.asarray(target, dtype=np.float64)
    if target.shape != (design.shape[0],) or not np.isfinite(target).all() or (not np.isfinite(alpha)) or (alpha <= 0):
        raise ValueError('Expected finite one-dimensional targets and positive alpha.')
    mean_y = target.mean()
    centered = target - mean_y
    result = lsmr(design, centered, damp=np.sqrt(alpha), atol=tolerance, btol=tolerance, conlim=1000000000000.0, maxiter=max_iterations)
    coef, stop, iterations = result[:3]
    if stop not in {0, 1, 2, 4, 5}:
        raise RuntimeError(f'Ridge solver did not converge; stop code {stop}; iterations {iterations}.')
    gradient = design.rmatvec(design.matvec(coef) - centered) + alpha * coef
    relative_gradient = np.linalg.norm(gradient) / max(1.0, np.linalg.norm(design.rmatvec(centered)))
    if not np.isfinite(coef).all() or relative_gradient > 1e-05:
        raise RuntimeError(f'Ridge optimality check failed; relative gradient {relative_gradient}。')
    model = RidgeModel(coef, float(mean_y - design.mean @ coef), float(alpha), design.expression_dim)
    diagnostics = {'stop_code': int(stop), 'solver_iterations': int(iterations), 'relative_gradient': float(relative_gradient), 'converged': True, 'note': 'LSMR iterations are not neural-network epochs.'}
    return (model, diagnostics)
