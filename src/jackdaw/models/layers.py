"""Building blocks of the Transformer, written out explicitly.

Linear layer (used via ``torch.nn.Linear``)
    y = x W^T + b. For x of shape (B, T, d_in) and W of shape (d_out, d_in), every
    position's vector is transformed independently by the same matrix.

LayerNorm (Ba et al., 2016)
    Normalises each position's vector to mean 0 and variance 1 across its
    d features, then rescales with learned gain gamma and shift beta:
        mu = mean(x),  var = mean((x - mu)^2)
        y  = gamma * (x - mu) / sqrt(var + eps) + beta
    Example: x = [1, 2, 3, 6] -> mu = 3, var = (4+1+0+9)/4 = 3.5, sd = 1.871
             y = [-1.069, -0.535, 0, 1.604]   (gamma = 1, beta = 0)
    Why: keeps activations at a stable scale however many layers are stacked,
    which makes optimisation much better behaved.

GELU (Hendrycks & Gimpel, 2016)
    GELU(x) = x * Phi(x), where Phi is the standard normal CDF,
            = 0.5 * x * (1 + erf(x / sqrt(2)))
    GELU(1) = 0.841, GELU(0) = 0, GELU(-1) = -0.159, GELU(-3) = -0.004.
    A smooth ReLU: large positive inputs pass, large negative ones are
    switched off, and small negative inputs leak slightly. Without some
    non-linearity, stacked linear layers would collapse into a single linear map.

Feed-forward network (applied to each position separately)
    FFN(x) = W2 GELU(W1 x + b1) + b2,   d -> 4d -> d
    Attention moves information *between* positions; the FFN then processes
    each position's gathered information. Most of a Transformer's parameters live here.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))   # gamma
        self.bias = nn.Parameter(torch.zeros(d))    # beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)  # biased variance, as in the paper
        return self.weight * (x - mu) / torch.sqrt(var + self.eps) + self.bias


def gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, dropout: float):
        super().__init__()
        self.fc_in = nn.Linear(d_model, d_hidden)
        self.fc_out = nn.Linear(d_hidden, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_out(gelu(self.fc_in(x))))
