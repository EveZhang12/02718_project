"""Edge-aware GINE, reusing Model 2's expression encoder and prediction head.

Operator reference: https://pytorch-geometric.readthedocs.io/en/2.6.1/generated/torch_geometric.nn.conv.GINEConv.html
Native PyTorch tensors implement the same aggregation formula without additional graph-learning or chemistry dependencies.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from model2.model import ExpressionEncoder, PredictionHead


@dataclass(frozen=True)
class ModelConfig:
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
        if min(self.expression_dim, self.atom_dim, self.bond_dim, self.graph_hidden,
               self.graph_layers, self.encoder_hidden, self.embedding_dim, self.head_hidden) < 1:
            raise ValueError("All network dimensions and graph-layer counts must be positive.")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout probability must be in [0, 1).")

    def to_dict(self):
        return asdict(self)


class GINELayer(nn.Module):
    """h'_i = MLP((1+ε)h_i + Σ_j ReLU(h_j + W_e e_ji))。"""
    def __init__(self, hidden, bond_dim):
        super().__init__()
        self.epsilon = nn.Parameter(torch.zeros(1))
        self.edge_projection = nn.Linear(bond_dim, hidden)
        self.update = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(),
                                    nn.Linear(2 * hidden, hidden))

    def forward(self, x, edge_index, edge_attr):
        source, target = edge_index
        messages = torch.relu(x[source] + self.edge_projection(edge_attr))
        neighbors = torch.zeros_like(x).index_add_(0, target, messages)
        return self.update((1 + self.epsilon) * x + neighbors)


class MolecularGraphEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.node_projection = nn.Linear(config.atom_dim, config.graph_hidden)
        self.layers = nn.ModuleList([GINELayer(config.graph_hidden, config.bond_dim)
                                     for _ in range(config.graph_layers)])
        self.readout = nn.Sequential(nn.Linear(config.graph_hidden, config.encoder_hidden), nn.ReLU(),
                                     nn.Dropout(config.dropout), nn.Linear(config.encoder_hidden, config.embedding_dim),
                                     nn.ReLU())

    def pool(self, graph):
        x = torch.relu(self.node_projection(graph.x))
        for layer in self.layers:
            x = torch.relu(layer(x, graph.edge_index, graph.edge_attr))
        sums = x.new_zeros((graph.graph_count, x.shape[1])).index_add_(0, graph.node_graph, x)
        counts = torch.bincount(graph.node_graph, minlength=graph.graph_count).to(x.dtype)
        return sums / counts[:, None]

    def forward(self, graph):
        # Propagate each unique drug once per batch, restore per-record embeddings, then apply independent dropout masks.
        return self.readout(self.pool(graph)[graph.row_graph])


class GraphExpressionModel(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.expression_encoder = ExpressionEncoder(config)
        self.drug_encoder = MolecularGraphEncoder(config)
        self.prediction_head = PredictionHead(config)

    def forward(self, expression, graph):
        cell = self.expression_encoder(expression)
        drug = self.drug_encoder(graph)
        return self.prediction_head(torch.cat([cell, drug], dim=-1)).squeeze(-1)
