"""Saving and restoring complete training state.

A checkpoint is everything needed to continue *exactly* where training stopped:
    model weights, optimizer state (AdamW's m and v), step counter, best
    validation loss, metric history, the tokenizer, the config, every RNG state,
    and the provenance record of how the weights were initialised.

Files are written to ``<name>.tmp`` first and then renamed, so an interruption
mid-write (Ctrl+C, power loss) can never leave a half-written checkpoint in
place of a good one.

Loading uses ``torch.load(weights_only=True)``, which refuses to unpickle
arbitrary Python objects: a checkpoint file cannot execute code when opened.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_FORMAT = 1


def capture_rng_state(batch_generator: torch.Generator) -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "batch": batch_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any], batch_generator: torch.Generator) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    batch_generator.set_state(state["batch"])
    if "cuda" in state and torch.cuda.is_available():
        n_devices = min(len(state["cuda"]), torch.cuda.device_count())
        for idx in range(n_devices):
            torch.cuda.set_rng_state(state["cuda"][idx], idx)


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": CHECKPOINT_FORMAT, **payload}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic rename on the same drive
    return path


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unsupported checkpoint format {payload.get('format')!r}")
    return payload


def load_trained_model(path: str | Path):
    """Rebuild model + tokenizer from a checkpoint alone. Returns (model, tokenizer, payload)."""
    from jackdaw.models import build_model
    from jackdaw.tokenizer import tokenizer_from_dict

    payload = load_checkpoint(path)
    tokenizer = tokenizer_from_dict(payload["tokenizer"])
    model = build_model(payload["config"]["model"], tokenizer.vocab_size)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, tokenizer, payload
