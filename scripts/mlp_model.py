"""Fingerprint MLP with separate expression and drug encoders."""
import torch
from torch import nn


class ExpressionEncoder(nn.Sequential):
    def __init__(self, dropout):
        super().__init__(
            nn.Linear(5000, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(),
        )


class PredictionHead(nn.Sequential):
    def __init__(self, dropout):
        super().__init__(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )


class FingerprintMLP(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.expression_encoder = ExpressionEncoder(dropout)
        self.drug_encoder = nn.Sequential(
            nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.prediction_head = PredictionHead(dropout)

    def forward(self, expression, fingerprints):
        cell = self.expression_encoder(expression)
        drug = self.drug_encoder(fingerprints)
        return self.prediction_head(torch.cat([cell, drug], dim=1)).squeeze(1)
