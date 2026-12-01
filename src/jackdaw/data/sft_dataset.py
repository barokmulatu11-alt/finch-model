"""Conversational SFT dataset validation, deterministic splitting, and masked batching."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Sequence

import torch

from jackdaw.tokenizer.bpe import BPETokenizer
from jackdaw.tokenizer.chat_format import IGNORE_INDEX, serialize_conversation


@dataclass(frozen=True)
class SFTExample:
    id: str
    messages: list[dict[str, str]]
    source: str = "curated"
    version: str = "1.0.0"


def validate_sft_example(example: SFTExample) -> bool:
    """Validates roles, non-empty content, and presence of at least one assistant turn."""
    if not example.messages:
        return False
    has_user = False
    has_assistant = False
    for msg in example.messages:
        role = msg.get("role", "").strip().lower()
        content = msg.get("content", "").strip()
        if role not in ("system", "user", "assistant") or not content:
            return False
        if role == "user":
            has_user = True
        elif role == "assistant":
            has_assistant = True
    return has_user and has_assistant


def conversation_fingerprint(messages: Sequence[dict[str, str]]) -> str:
    """Canonical SHA-256 fingerprint to prevent train/val leakage."""
    canonical = json.dumps(
        [{"role": m["role"].strip().lower(), "content": m["content"].strip()} for m in messages],
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split_sft_dataset(
    examples: Sequence[SFTExample],
    val_fraction: float = 0.1,
    seed: int = 1337,
) -> tuple[list[SFTExample], list[SFTExample]]:
    """
    Filters invalid examples, deduplicates by conversation fingerprint,
    and performs a deterministic train/val split with zero leakage.
    """
    seen: set[str] = set()
    valid: list[SFTExample] = []
    for ex in examples:
        if not validate_sft_example(ex):
            continue
        fp = conversation_fingerprint(ex.messages)
        if fp in seen:
            continue
        seen.add(fp)
        valid.append(ex)

    rng = random.Random(seed)
    shuffled = list(valid)
    rng.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_fraction)) if len(shuffled) >= 2 else 0
    val_set = shuffled[:val_count]
    train_set = shuffled[val_count:]
    return train_set, val_set


def collate_sft_batch(
    examples: Sequence[SFTExample],
    tokenizer: BPETokenizer,
    context_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Encodes a batch of SFT examples into (x, y) tensors of shape (B, T).
    Pads `x` with `<pad>` and `y` with IGNORE_INDEX (-100) so padding never contributes to loss.
    """
    pad_id = tokenizer.special_ids.get("<pad>", 0)
    seqs_x: list[list[int]] = []
    seqs_y: list[list[int]] = []

    for ex in examples:
        ser = serialize_conversation(ex.messages, tokenizer)
        x = ser.input_ids[:context_length]
        y = ser.target_ids[:context_length]
        if not x or all(t == IGNORE_INDEX for t in y):
            continue
        pad_len = context_length - len(x)
        if pad_len > 0:
            x = x + [pad_id] * pad_len
            y = y + [IGNORE_INDEX] * pad_len
        seqs_x.append(x)
        seqs_y.append(y)

    if not seqs_x:
        raise ValueError("No valid non-empty sequences in SFT batch.")

    return torch.tensor(seqs_x, dtype=torch.long), torch.tensor(seqs_y, dtype=torch.long)
