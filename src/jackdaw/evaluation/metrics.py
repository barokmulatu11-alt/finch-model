"""Softmax, cross-entropy and the numbers derived from them, written out explicitly.

Softmax
    Turns a vector of V real-valued scores ("logits") z into a probability
    distribution:   p_i = exp(z_i) / sum_j exp(z_j)
    Example: z = [2, 1, 0]  ->  exp = [7.389, 2.718, 1.000], sum = 11.107
             p = [0.665, 0.245, 0.090]
    Subtracting max(z) first gives the same p (the factor exp(-max) cancels)
    but prevents exp() from overflowing for large logits.

Cross-entropy (negative log-likelihood)
    For the correct next token y, the loss is  L = -log p_y.
    Using the example above with y = 0:  L = -log(0.665) = 0.408.
    If the model put probability 1 on y the loss would be 0; if it were
    uniform over V tokens, p_y = 1/V and L = log V. That gives the sanity check
    used throughout Jackdaw: an untrained model should score about log V.
    Averaged over many tokens this is the "loss" we minimise.

    log p_y = z_y - log(sum_j exp z_j)   ("log-sum-exp")
    so we never form tiny probabilities and take their log: more stable.

Derived numbers
    perplexity = exp(L): "the model is as unsure as a uniform choice among
                 this many tokens". Uniform over 94 tokens -> perplexity 94.
    bits per token = L / ln 2: the average code length to transmit the text.
"""

from __future__ import annotations

import math

import torch


def logsumexp(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    m = logits.max(dim=dim, keepdim=True).values
    return (m + torch.log(torch.exp(logits - m).sum(dim=dim, keepdim=True))).squeeze(dim)


def log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return logits - logsumexp(logits, dim=dim).unsqueeze(dim)


def softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    e = torch.exp(shifted)
    return e / e.sum(dim=dim, keepdim=True)


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """Mean negative log-likelihood.

    logits:  (N, V) unnormalised scores
    targets: (N,)   correct token ids; positions equal to ``ignore_index`` (default -100)
                    are excluded, e.g. user text in chat training (see jackdaw/chat/data.py)
    returns: scalar tensor (differentiable), the mean over the non-ignored positions
    """
    if logits.dim() != 2 or targets.dim() != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError(f"expected logits (N, V) and targets (N,), got {tuple(logits.shape)} and {tuple(targets.shape)}")
    log_probs = log_softmax(logits, dim=-1)                          # (N, V)
    keep = targets != ignore_index
    if not bool(keep.any()):
        return logits.sum() * 0.0  # nothing to learn from: zero loss, zero gradient, graph kept
    correct = log_probs[keep].gather(1, targets[keep].unsqueeze(1)).squeeze(1)  # log p_y per kept row
    return -correct.mean()


def perplexity(loss: float) -> float:
    return math.exp(loss)


def bits_per_token(loss: float) -> float:
    return loss / math.log(2)


def count_bigram_cross_entropy(train_ids: torch.Tensor, eval_ids: torch.Tensor, vocab_size: int, alpha: float = 0.1) -> float:
    """Reference loss of the best possible *counting* bigram model.

    Count how often token b follows token a in the training data, add a small
    pseudo-count ``alpha`` to every cell (so unseen pairs are not probability 0),
    normalise each row, then measure cross-entropy on ``eval_ids``.

    A neural bigram model is the same family of distributions learned by
    gradient descent instead of counting, so its validation loss should approach
    (but not beat by much) this number. It is an independent check that
    training converged to the right answer.
    """
    pairs = train_ids[:-1] * vocab_size + train_ids[1:]
    counts = torch.bincount(pairs, minlength=vocab_size * vocab_size).view(vocab_size, vocab_size).double()
    probs = (counts + alpha) / (counts + alpha).sum(dim=1, keepdim=True)
    nll = -torch.log(probs[eval_ids[:-1], eval_ids[1:]])
    return nll.mean().item()
