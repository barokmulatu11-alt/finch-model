"""Stage A: the character-level bigram language model.

What it does
    Predicts the next character from the *current character only*:
        P(next = j | current = i) = softmax(W[i])_j
    The whole model is one V x V matrix of learnable numbers W.
    Row i holds the logits (scores) for "what follows character i".

Why it exists
    It is the smallest model that exercises the full machinery: an embedding
    lookup, softmax, cross-entropy, backpropagation, an optimizer, checkpoints
    and sampling. If this pipeline cannot drive a bigram model to the
    count-based optimum, a Transformer will not work either.

Embeddings, seen from here
    Looking up row i of W is exactly multiplying a one-hot vector by W:
        onehot(i) @ W = W[i]       e.g. [0, 1, 0] @ [[a, b, c],
                                                     [d, e, f],   = [d, e, f]
                                                     [g, h, i]]
    So W is an embedding table whose embedding dimension equals the vocabulary
    size, and the "embedding" of character i is directly its next-character
    logits. A Transformer uses a smaller embedding (e.g. 128) and computes the
    logits with further layers.

Shapes
    input  idx      (B, T)      integer token ids
    output logits   (B, T, V)   scores for the token at position t+1
    output loss     scalar      mean cross-entropy, if targets (B, T) are given

Initialisation
    W ~ Normal(0, init_std^2) with init_std = 0.02. Small random values make
    every row of softmax(W) nearly uniform, so the starting loss is close to
    log V (log 94 = 4.54). Random rather than zero so that the provenance check
    can prove weights came from *this* seeded initialisation. (For a bigram
    table zeros would also train fine; for deep networks, random init is
    essential to break symmetry between units.)

What can go wrong
    - A large init_std (e.g. 1.0) starts with confident, random predictions and
      a loss well above log V: training then first spends steps "unlearning".
    - The model can never use more than one character of context, so its loss
      plateaus around 2.4-2.5 nats/char on English. That ceiling is the point:
      it motivates attention in Stage C.
"""

from __future__ import annotations

import torch
from torch import nn

from jackdaw.evaluation.metrics import cross_entropy


class BigramLanguageModel(nn.Module):
    context_length = 1  # generation only needs to feed the most recent token

    def __init__(self, vocab_size: int, init_std: float = 0.02, generator: torch.Generator | None = None):
        super().__init__()
        self.vocab_size = vocab_size
        self.init_std = init_std
        self.logit_table = nn.Parameter(torch.empty(vocab_size, vocab_size))
        self.reset_parameters(generator)

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        self.logit_table.normal_(mean=0.0, std=self.init_std, generator=generator)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        if idx.dim() != 2:
            raise ValueError(f"idx must have shape (B, T), got {tuple(idx.shape)}")
        logits = self.logit_table[idx]  # (B, T, V): row lookup == one-hot @ W
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T))
        return logits, loss
