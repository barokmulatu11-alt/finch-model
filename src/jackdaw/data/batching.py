"""Sampling training examples from a long stream of token ids.

The whole training text is one 1-D tensor of token ids ``data``. A training
example is a window of ``T + 1`` consecutive tokens:

    data:     ... 31 52 45  0 54 ...
    window:       31 52 45  0 54          (T + 1 = 5)
    x (input):    31 52 45  0             positions 0..T-1
    y (target):      52 45  0 54          positions 1..T  (x shifted left by one)

At every position t the model sees x[..t] and must predict y[t] = x[t+1].
One window therefore holds T prediction problems, so a batch of B windows
gives B*T training examples per optimisation step.
"""

from __future__ import annotations

import torch


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    context_length: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(x, y)``, each of shape ``(batch_size, context_length)``, dtype long."""
    if data.dim() != 1:
        raise ValueError("data must be a 1-D tensor of token ids")
    if len(data) <= context_length:
        raise ValueError(f"data has {len(data)} tokens; need more than context_length={context_length}")
    max_start = len(data) - context_length - 1
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    offsets = torch.arange(context_length + 1)
    windows = data[starts.unsqueeze(1) + offsets].long()  # (B, T+1); compact int16 storage -> int64 ids
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()
