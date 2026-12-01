"""Model registry: build a model from the ``model`` section of a config."""

from __future__ import annotations

import torch

from jackdaw.models.transformer import TransformerLanguageModel


def __getattr__(name: str):
    if name == "BigramLanguageModel":
        from jackdaw.models.bigram import BigramLanguageModel

        return BigramLanguageModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_model(model_cfg: dict, vocab_size: int, generator: torch.Generator | None = None) -> torch.nn.Module:
    kind = model_cfg["type"]
    if kind == "bigram":
        from jackdaw.models.bigram import BigramLanguageModel

        return BigramLanguageModel(vocab_size, init_std=model_cfg.get("init_std", 0.02), generator=generator)
    if kind == "transformer":
        return TransformerLanguageModel(
            vocab_size,
            d_model=model_cfg["d_model"],
            n_heads=model_cfg["n_heads"],
            n_layers=model_cfg["n_layers"],
            context_length=model_cfg["context_length"],
            d_ff=model_cfg.get("d_ff"),
            dropout=model_cfg.get("dropout", 0.1),
            tie_weights=model_cfg.get("tie_weights", True),
            init_std=model_cfg.get("init_std", 0.02),
            generator=generator,
            attention=model_cfg.get("attention", "explicit"),
        )
    raise ValueError(f"Unknown model type {kind!r}")


__all__ = ["BigramLanguageModel", "TransformerLanguageModel", "build_model"]
