"""Masked (causal) multi-head self-attention.

Intuition
    Each position asks a question (query), advertises what it contains (key),
    and offers some content (value). A position collects a weighted average of
    the values of earlier positions, weighted by how well its query matches their keys.

Single head, for a sequence X of shape (T, d)
    Q = X Wq,  K = X Wk,  V = X Wv                        each (T, d_h)
    S = Q K^T / sqrt(d_h)                                 (T, T): S[t, s] = match of query t with key s
    S[t, s] = -inf  for s > t                             causal mask: no peeking at the future
    A = softmax(S) along each row                         (T, T): each row sums to 1
    out = A V                                             (T, d_h): row t mixes values of positions <= t

    Why divide by sqrt(d_h)? If q and k have d_h independent components of
    variance 1, then q·k has variance d_h. Unscaled, the scores grow with
    d_h and the softmax saturates to near one-hot, where gradients vanish.
    Dividing by sqrt(d_h) keeps the score variance at 1.

    Worked example (T = 3, d_h = 1, scale 1): q = k = v = [1, 2, 3]
        S = q k^T = [[1, 2, 3],      masked ->  [[1, -inf, -inf],
                     [2, 4, 6],                  [2,    4, -inf],
                     [3, 6, 9]]                  [3,    6,    9]]
        A = row softmax           = [[1,     0,     0    ],
                                     [0.119, 0.881, 0    ],
                                     [0.002, 0.047, 0.950]]
        out = A v = [1.000, 1.881, 2.948]
    Position 0 can only attend to itself; position 2 mostly attends to itself
    here because its key matches best.

Causal masking
    Setting future scores to -inf makes exp(-inf) = 0, so after softmax the
    weights on future positions are exactly zero. Training predicts token t+1
    at every position t in parallel; without the mask, position t could simply
    read token t+1 from the input and the model would learn to cheat.
    tests/test_transformer.py checks that changing future tokens never changes
    earlier outputs, and that earlier logits get zero gradient from future inputs.

Multiple heads
    h heads with d_h = d / h each run attention independently, with different
    learned projections, so they can attend to different things (for example
    the previous token, the start of the sentence, a matching quote mark). Their
    outputs are concatenated back to width d and mixed by an output matrix Wo.
    All heads' Wq, Wk, Wv are stored as one (d, 3d) matrix for efficiency;
    reshaping splits it into heads.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from jackdaw.evaluation.metrics import softmax


class CausalSelfAttention(nn.Module):
    """impl="explicit" (default) is the readable reference implementation above.

    impl="sdpa" computes exactly the same function with PyTorch's fused
    scaled_dot_product_attention (is_causal=True). It never materialises the (T x T)
    attention matrices, which saves several hundred MB per training step at context 256.
    tests/test_transformer.py checks the two agree. Recording attention maps for
    inspection always uses the explicit path.
    """

    def __init__(self, d_model: int, n_heads: int, context_length: int, dropout: float, impl: str = "explicit"):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        if impl not in ("explicit", "sdpa"):
            raise ValueError(f"unknown attention impl {impl!r}")
        self.impl = impl
        self.dropout_p = dropout
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)   # Wq, Wk, Wv for all heads, side by side
        self.proj = nn.Linear(d_model, d_model)      # Wo
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        # mask[t, s] = True where s <= t (allowed). Not a parameter: never trained, not saved.
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)
        self.last_attention: torch.Tensor | None = None  # filled when record_attention is True
        self.record_attention = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        h, dh = self.n_heads, self.d_head
        q, k, v = self.qkv(x).split(d, dim=-1)                       # 3 x (B, T, d)
        # (B, T, d) -> (B, T, h, dh) -> (B, h, T, dh): each head gets its own slice of features
        q = q.view(B, T, h, dh).transpose(1, 2)
        k = k.view(B, T, h, dh).transpose(1, 2)
        v = v.view(B, T, h, dh).transpose(1, 2)

        if self.impl == "sdpa" and not self.record_attention:
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, d)
            return self.resid_dropout(self.proj(out))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)           # (B, h, T, T)
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        weights = softmax(scores, dim=-1)                            # rows sum to 1, future = 0
        if self.record_attention:
            self.last_attention = weights.detach()
        weights = self.attn_dropout(weights)
        out = weights @ v                                            # (B, h, T, dh)

        out = out.transpose(1, 2).contiguous().view(B, T, d)         # concatenate heads
        return self.resid_dropout(self.proj(out))
