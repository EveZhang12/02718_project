"""Model 2: a molecular-fingerprint MLP with an expression encoder.

Model 3 can reuse the expression encoder and prediction head to control other factors in the drug-representation comparison.
Layer widths, dropout, and concatenation are disclosed initial implementation choices; the proposal does not specify them.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    expression_dim: int = 5000
    fingerprint_dim: int = 2048
    encoder_hidden: int = 256
    embedding_dim: int = 128
    head_hidden: int = 128
    dropout: float = 0.1

    def __post_init__(self):
        if min(self.expression_dim, self.fingerprint_dim, self.encoder_hidden,
               self.embedding_dim, self.head_hidden) <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("Network dimensions must be positive and dropout must lie in [0, 1).")

    def to_dict(self):
        return asdict(self)


class ExpressionEncoder(nn.Sequential):
    def __init__(self, config):
        super().__init__(nn.Linear(config.expression_dim, config.encoder_hidden), nn.ReLU(),
                         nn.Dropout(config.dropout), nn.Linear(config.encoder_hidden, config.embedding_dim),
                         nn.ReLU())


class PredictionHead(nn.Sequential):
    """Prediction head: combine equally sized cell/drug embeddings and output an unrestricted log IC50 value."""
    def __init__(self, config):
        super().__init__(nn.Linear(2 * config.embedding_dim, config.head_hidden), nn.ReLU(),
                         nn.Dropout(config.dropout), nn.Linear(config.head_hidden, 1))


class FingerprintExpressionMLP(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.expression_encoder = ExpressionEncoder(config)
        self.drug_encoder = nn.Sequential(
            nn.Linear(config.fingerprint_dim, config.encoder_hidden), nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(config.encoder_hidden, config.embedding_dim), nn.ReLU())
        self.prediction_head = PredictionHead(config)

    def forward(self, expression, fingerprints):
        cell = self.expression_encoder(expression)
        drug = self.drug_encoder(fingerprints)
        return self.prediction_head(torch.cat([cell, drug], dim=-1)).squeeze(-1)

