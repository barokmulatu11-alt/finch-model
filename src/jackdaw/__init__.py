"""Jackdaw: an educational language model built from nothing and trained on a CPU.

Package layout
--------------
- ``jackdaw.data``        text cleaning, train/val splitting, batch sampling
- ``jackdaw.tokenizer``   tokenizers implemented from scratch
- ``jackdaw.models``      model architectures (bigram now, Transformer later)
- ``jackdaw.training``    optimizers, trainer loop, checkpoints
- ``jackdaw.generation``  autoregressive sampling
- ``jackdaw.evaluation``  loss / perplexity metrics, provenance checks, plots
- ``jackdaw.utils``       config, seeding, logging, resource estimates
"""

__version__ = "0.1.0"
