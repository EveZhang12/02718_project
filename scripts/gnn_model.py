"""Bond-aware message passing with the MLP's expression encoder and prediction head."""
import torch
from torch import nn

from mlp_model import ExpressionEncoder, PredictionHead


def make_graph_tensors(graphs):
    """Keep the registered molecules as one disconnected graph batch."""
    atom_counts = torch.from_numpy(
        (graphs["atom_ptr"][1:] - graphs["atom_ptr"][:-1]).copy()
    )
    edges = torch.from_numpy(graphs["edge_index"])
    return {
        "atoms": torch.from_numpy(graphs["atom_features"]),
        "edges": edges,
        "bonds": torch.from_numpy(graphs["edge_features"]),
        "atom_batch": torch.repeat_interleave(torch.arange(len(atom_counts)), atom_counts),
        "atom_counts": atom_counts,
        "degree": torch.bincount(edges[1], minlength=int(atom_counts.sum())).clamp_min(1),
    }


class BondMessageLayer(nn.Module):
    def __init__(self, width=64, dropout=0.1):
        super().__init__()
        self.message = nn.Linear(width + 14, width)
        self.update = nn.Linear(2 * width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes, graphs):
        source, target = graphs["edges"]
        messages = torch.relu(self.message(torch.cat([nodes[source], graphs["bonds"]], dim=1)))
        neighbors = torch.zeros_like(nodes)
        neighbors.index_add_(0, target, messages)
        neighbors = neighbors / graphs["degree"].unsqueeze(1)
        updated = torch.relu(self.update(torch.cat([nodes, neighbors], dim=1)))
        return self.dropout(updated)


class MolecularGraphEncoder(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.atom_projection = nn.Linear(53, 64)
        self.layers = nn.ModuleList([BondMessageLayer(64, dropout) for _ in range(2)])
        self.readout = nn.Linear(64, 128)

    def forward(self, graphs):
        nodes = torch.relu(self.atom_projection(graphs["atoms"]))
        for layer in self.layers:
            nodes = layer(nodes, graphs)
        pooled = nodes.new_zeros((len(graphs["atom_counts"]), nodes.shape[1]))
        pooled.index_add_(0, graphs["atom_batch"], nodes)
        pooled = pooled / graphs["atom_counts"].unsqueeze(1)
        return torch.relu(self.readout(pooled))


class MolecularGNN(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.expression_encoder = ExpressionEncoder(dropout)
        self.drug_encoder = MolecularGraphEncoder(dropout)
        self.prediction_head = PredictionHead(dropout)

    def forward(self, expression, drug_indices, graphs):
        cell = self.expression_encoder(expression)
        drug = self.drug_encoder(graphs)[drug_indices]
        return self.prediction_head(torch.cat([cell, drug], dim=1)).squeeze(1)
