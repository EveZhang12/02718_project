"""Model 2（模型二）：分子指纹多层感知机与表达编码器。

表达编码器和预测模块可供 Model 3（模型三）复用，以控制药物表征比较的其他变量。
层宽、随机屏蔽比例和拼接方式是公开的初版选择，Proposal（项目方案）没有指定这些参数。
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
            raise ValueError("网络维度必须为正数，Dropout（随机屏蔽）比例应在 [0,1) 内。")

    def to_dict(self):
        return asdict(self)


class ExpressionEncoder(nn.Sequential):
    def __init__(self, config):
        super().__init__(nn.Linear(config.expression_dim, config.encoder_hidden), nn.ReLU(),
                         nn.Dropout(config.dropout), nn.Linear(config.encoder_hidden, config.embedding_dim),
                         nn.ReLU())


class PredictionHead(nn.Sequential):
    """预测模块：接受相同维度的细胞与药物表示，输出不受区间限制的对数半数抑制浓度。"""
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

