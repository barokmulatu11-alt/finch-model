"""Stage C: a GPT-style decoder-only Transformer language model.

Data flow, for token ids of shape (B, T)
    x = TokenEmb(ids) + PosEmb(0..T-1)                      (B, T, d)
    x = Dropout(x)
    repeat n_layers times (one "block"):
        x = x + Attention(LayerNorm(x))                     mix information across positions
        x = x + FeedForward(LayerNorm(x))                   process each position
    x = LayerNorm(x)
    logits = x @ E^T                                        (B, T, V): next-token scores

Residual connections ("x = x + f(x)")
    Each sub-layer adds a correction to a running "residual stream" instead
    of replacing it. The derivative of x + f(x) with respect to x is
    1 + f'(x), so gradients always have a direct path back through every layer
    (the "1"). This is what lets deep stacks train. At initialisation f is small,
    so every block starts close to the identity function.

Pre-LayerNorm
    The LayerNorm sits *inside* each branch (GPT-2 style). The residual stream
    itself is never normalised until the very end, which keeps that gradient
    path clean.

Weight tying
    The output layer reuses the token embedding matrix E (logits = x E^T): a
    token's input vector doubles as the pattern that predicts it. This saves
    V*d parameters (131k here) and is a well-known regulariser (Press & Wolf, 2017).

Initialisation, all from one seeded generator
    - embeddings and Linear weights ~ Normal(0, 0.02^2)
    - the Linear layers that write INTO the residual stream (attention output,
      second FFN layer) use std 0.02 / sqrt(2 * n_layers). There are 2 such
      writes per block, and their sum would otherwise grow with depth (GPT-2).
    - biases = 0 and LayerNorm gain = 1, shift = 0. These are fixed constants by
      design: a random LayerNorm gain would randomly rescale features, and the
      random weight matrices already break the symmetry between units.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from jackdaw.evaluation.metrics import cross_entropy
from jackdaw.models.attention import CausalSelfAttention
from jackdaw.models.embeddings import PositionalEmbedding, TokenEmbedding
from jackdaw.models.layers import FeedForward, LayerNorm


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, context_length: int, d_ff: int, dropout: float,
                 attention: str = "explicit"):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context_length, dropout, impl=attention)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 4,
                 context_length: int = 128, d_ff: int | None = None, dropout: float = 0.1,
                 tie_weights: bool = True, init_std: float = 0.02, generator: torch.Generator | None = None,
                 attention: str = "explicit"):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model, self.n_heads, self.n_layers = d_model, n_heads, n_layers
        self.init_std = init_std
        self.tie_weights = tie_weights
        d_ff = d_ff or 4 * d_model

        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.position_embedding = PositionalEmbedding(context_length, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, context_length, d_ff, dropout, attention)
                                    for _ in range(n_layers))
        self.ln_final = LayerNorm(d_model)
        self.output_weight = None if tie_weights else nn.Parameter(torch.empty(vocab_size, d_model))
        self.reset_parameters(generator)

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        std, resid_std = self.init_std, self.init_std / math.sqrt(2 * self.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("ffn.fc_out.weight"):
                p.normal_(0.0, resid_std, generator=generator)
            elif p.dim() >= 2:   # embeddings, Linear weights, untied output matrix
                p.normal_(0.0, std, generator=generator)
            elif name.endswith("ln1.weight") or name.endswith("ln2.weight") or name.endswith("ln_final.weight"):
                p.fill_(1.0)     # LayerNorm gain
            else:
                p.zero_()        # biases and LayerNorm shift

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        if idx.dim() != 2:
            raise ValueError(f"idx must have shape (B, T), got {tuple(idx.shape)}")
        B, T = idx.shape
        x = self.token_embedding(idx) + self.position_embedding(T)     # (B, T, d)
        x = self.embed_dropout(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)
        out_w = self.token_embedding.weight if self.tie_weights else self.output_weight
        logits = x @ out_w.T                                            # (B, T, V)
        loss = None
        if targets is not None:
            loss = cross_entropy(logits.reshape(B * T, self.vocab_size), targets.reshape(B * T))
        return logits, loss

    def parameter_breakdown(self) -> dict[str, int]:
        groups: dict[str, int] = {}
        for name, p in self.named_parameters():
            key = name.split(".")[0] if not name.startswith("blocks.") else "blocks." + ".".join(name.split(".")[2:3])
            groups[key] = groups.get(key, 0) + p.numel()
        return groups

    def activation_numbers(self, batch_size: int, context_length: int) -> int:
        """Rough count of floats kept for backprop, excluding the output logits (see utils/resources.py).

        Per block: ~18 activations of width d per position (LayerNorm in/out, Q, K, V,
        attention output, projections, the 4d-wide FFN hidden layer before and after GELU,
        residuals) plus 3 attention maps of size T x T per head (scores, softmax, dropout).
        """
        B, T, d, h = batch_size, context_length, self.d_model, self.n_heads
        return self.n_layers * (18 * B * T * d + 3 * B * h * T * T) + 2 * B * T * d
