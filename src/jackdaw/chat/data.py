"""Packing conversations into fixed-length training rows with loss masks.

Each training row holds L = context_length + 1 token ids (inputs are row[:-1], targets
row[1:]). Whole conversations are packed into rows one after another, separated by
<eos>, and the rest of a row is filled with <pad>:

    row: <|user|>Hi<|end|><|assistant|>Hello!<|end|><eos><|user|>What is 2+2?<|end|>... <pad><pad>
    mask:  0     0   0       0          1     1    0     0 ...                            0    0

- A conversation is never split across rows: a reply cut off from its question would
  teach answers without questions. Conversations longer than one row are dropped (and
  counted), not truncated.
- Targets whose mask is 0 are set to IGNORE_INDEX (-100), so the loss ignores them.
- Packing is deterministic: conversations are ordered by a seeded shuffle, then placed
  first-fit in that order.
- Conversations in the same row can attend to each other through the causal mask (they
  are separated by <eos>). This is standard practice for packed training. It wastes a
  little context but leaks nothing between splits.
"""

from __future__ import annotations

import random

import torch

IGNORE_INDEX = -100


class PackedChatRows:
    def __init__(self, examples: list[tuple[list[int], list[bool]]], context_length: int,
                 eos_id: int, pad_id: int, seed: int = 0):
        L = context_length + 1
        order = list(range(len(examples)))
        random.Random(seed).shuffle(order)
        rows: list[list[int]] = []
        masks: list[list[bool]] = []
        cur_ids: list[int] = []
        cur_mask: list[bool] = []
        self.dropped_too_long = 0
        for i in order:
            ids, mask = examples[i]
            if len(ids) > L:
                self.dropped_too_long += 1
                continue
            sep = 1 if cur_ids else 0
            if len(cur_ids) + sep + len(ids) > L:
                rows.append(cur_ids)
                masks.append(cur_mask)
                cur_ids, cur_mask, sep = [], [], 0
            if sep:
                cur_ids.append(eos_id)
                cur_mask.append(False)
            cur_ids += ids
            cur_mask += mask
        if cur_ids:
            rows.append(cur_ids)
            masks.append(cur_mask)
        if not rows:
            raise ValueError("no conversation fits in the context window")
        self.ids = torch.full((len(rows), L), pad_id, dtype=torch.int16 if pad_id < 32768 else torch.int32)
        self.mask = torch.zeros((len(rows), L), dtype=torch.bool)
        for r, (ids, mask) in enumerate(zip(rows, masks)):
            self.ids[r, :len(ids)] = torch.tensor(ids, dtype=self.ids.dtype)
            self.mask[r, :len(mask)] = torch.tensor(mask)
        self.n_examples = len(examples) - self.dropped_too_long
        self.n_target_tokens = int(self.mask[:, 1:].sum())
        self.context_length = context_length

    def __len__(self) -> int:
        return self.ids.shape[0]

    def get_batch(self, batch_size: int, context_length: int, generator: torch.Generator | None = None):
        if context_length != self.context_length:
            raise ValueError(f"rows were packed for context {self.context_length}, not {context_length}")
        idx = torch.randint(0, len(self), (batch_size,), generator=generator)
        rows = self.ids[idx].long()
        x = rows[:, :-1].contiguous()
        y = rows[:, 1:].clone()
        y[~self.mask[idx, 1:]] = IGNORE_INDEX
        return x, y
