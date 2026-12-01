"""Token and positional embeddings.

Token embedding
    A learned table E of shape (V, d). Token id i becomes the vector E[i],
    the same as onehot(i) @ E (see bigram.py). Similar tokens are pushed toward
    similar vectors by training, because they need to produce similar predictions.

Positional embedding
    Attention by itself is order-blind: it sees a *set* of vectors. Shuffling
    the input positions would just shuffle the outputs. To give the model word
    order, each position p in 0..T-1 gets its own learned vector P[p] (shape
    (context_length, d)), which is ADDED to the token vector:

        x[t] = E[token_t] + P[t]

    Example (d = 2): E["cat"] = [0.5, -1.0], P[3] = [0.1, 0.2]  ->  x = [0.6, -0.8].
    "cat" at position 3 and "cat" at position 7 now have different vectors.

    Learned positions (GPT-2 style) are the simplest choice. The cost is that the
    model cannot handle positions beyond ``context_length``: there is no P[128]
    when the table has 128 rows. Sinusoidal or rotary encodings avoid that
    limit, but they are not needed here.
"""

from __future__ import annotations

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.weight[idx]  # (B, T) -> (B, T, d)


class PositionalEmbedding(nn.Module):
    def __init__(self, context_length: int, d_model: int):
        super().__init__()
        self.context_length = context_length
        self.weight = nn.Parameter(torch.empty(context_length, d_model))

    def forward(self, T: int) -> torch.Tensor:
        if T > self.context_length:
            raise ValueError(f"sequence length {T} exceeds context_length {self.context_length}")
        return self.weight[:T]  # (T, d), broadcast over the batch when added
