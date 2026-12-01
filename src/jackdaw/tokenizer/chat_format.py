"""Backward-compatible chat tokenizer versioning, serialization, and embedding expansion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

from jackdaw.tokenizer.bpe import BPETokenizer

TOKENIZER_VERSION = "finch_chat_v1"
IGNORE_INDEX = -100

CHAT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<eos>",
    "<pad>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
)


@dataclass(frozen=True)
class SerializedChat:
    input_ids: list[int]
    target_ids: list[int]
    loss_mask: list[int]


def build_chat_tokenizer(merges: list[tuple[int, int]]) -> BPETokenizer:
    """Creates a versioned chat BPE tokenizer with explicit role and turn tokens."""
    return BPETokenizer(merges=merges, special_tokens=CHAT_SPECIAL_TOKENS)


def serialize_conversation(
    messages: Sequence[dict[str, str]],
    tokenizer: BPETokenizer,
    add_generation_prompt: bool = False,
) -> SerializedChat:
    """
    Serializes a multi-turn conversation into token IDs and assistant-only targets.
    System and user tokens are masked with IGNORE_INDEX (-100) in `target_ids`.
    Assistant response tokens and their trailing `<|end|>` token are unmasked.
    """
    ids: list[int] = []
    mask: list[int] = []

    for msg in messages:
        role = msg.get("role", "").strip().lower()
        content = msg.get("content", "").strip()
        if role not in ("system", "user", "assistant") or not content:
            raise ValueError(f"Invalid message in conversation: role={role!r}")

        role_tok = f"<|{role}|>"
        if role_tok not in tokenizer.special_ids or "<|end|>" not in tokenizer.special_ids:
            raise ValueError("Tokenizer is missing required chat special tokens.")

        role_id = tokenizer.special_ids[role_tok]
        end_id = tokenizer.special_ids["<|end|>"]
        content_ids = tokenizer.encode(content)

        # Role header is never trained on (masked = 0)
        ids.append(role_id)
        mask.append(0)

        is_assistant = role == "assistant"
        for tid in content_ids:
            ids.append(tid)
            mask.append(1 if is_assistant else 0)

        ids.append(end_id)
        mask.append(1 if is_assistant else 0)

    if add_generation_prompt:
        ids.append(tokenizer.special_ids["<|assistant|>"])
        mask.append(0)

    if len(ids) < 2:
        return SerializedChat(input_ids=ids, target_ids=[], loss_mask=[])

    input_ids = ids[:-1]
    next_ids = ids[1:]
    next_mask = mask[1:]
    target_ids = [tok if m == 1 else IGNORE_INDEX for tok, m in zip(next_ids, next_mask)]

    return SerializedChat(input_ids=input_ids, target_ids=target_ids, loss_mask=next_mask)


@torch.no_grad()
def expand_model_embeddings(model: nn.Module, new_vocab_size: int, init_std: float = 0.02) -> None:
    """
    Expands `token_embedding` (and `output_weight` if untied) to `new_vocab_size`
    while preserving all existing Finch 1.0 weights.
    """
    old_emb = model.token_embedding.weight
    old_vocab, d_model = old_emb.shape
    if new_vocab_size <= old_vocab:
        return

    new_weight = torch.empty(new_vocab_size, d_model, device=old_emb.device, dtype=old_emb.dtype)
    new_weight.normal_(0.0, init_std)
    new_weight[:old_vocab].copy_(old_emb)
    model.token_embedding.weight = nn.Parameter(new_weight)
    model.vocab_size = new_vocab_size

    if getattr(model, "output_weight", None) is not None:
        old_out = model.output_weight
        new_out = nn.Parameter(torch.empty(new_vocab_size, d_model, device=old_out.device, dtype=old_out.dtype))
        new_out.normal_(0.0, init_std)
        new_out[:old_vocab].copy_(old_out)
        model.output_weight = new_out
