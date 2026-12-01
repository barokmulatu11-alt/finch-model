"""Reproducible randomness.

Three things in Jackdaw are random:
  1. weight initialisation        (seeded ``torch.Generator`` passed to the model)
  2. which training windows a batch contains (a dedicated batch ``torch.Generator``)
  3. dropout and sampling         (the global torch RNG / a sampling generator)

``set_seed`` seeds every global RNG so a run with the same config and seed
produces the same numbers on the same machine and library versions.
(Bit-for-bit equality across different CPUs or PyTorch versions is not
guaranteed: floating-point reductions can be ordered differently.)
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_generator(seed: int) -> torch.Generator:
    """A private RNG stream, independent of the global one."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g
