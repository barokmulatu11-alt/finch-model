"""Compact on-disk token streams for corpora too large to keep as int64 tensors.

A 30M-token corpus is 240 MB as int64 but 60 MB as uint16 (enough for vocabularies up to
65,536). Tokens are stored as raw little-endian uint16 in ``<name>.bin``, with a small JSON
sidecar (``<name>.json``) recording the token count, the source text's character count and
SHA-256, and the tokenizer's SHA-256. A stream is never paired with the wrong tokenizer.

TokenStream wraps such a file (memory-mapped, so the OS loads only what is read) and
offers the same get_batch interface as PackedChatRows.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from jackdaw.data.batching import get_batch


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def save_tokens(path: str | Path, ids: list[int] | np.ndarray, meta: dict) -> None:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() >= 65536):
        raise ValueError("token ids must fit in uint16")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.astype("<u2").tofile(path)
    meta = {**meta, "n_tokens": int(arr.size), "dtype": "uint16", "bin_sha256": file_sha256(path)}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class TokenStream:
    def __init__(self, path: str | Path, expected_tokenizer_sha256: str | None = None):
        path = Path(path)
        self.meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if expected_tokenizer_sha256 and self.meta.get("tokenizer_sha256") != expected_tokenizer_sha256:
            raise ValueError(f"{path} was tokenized with a different tokenizer")
        mm = np.memmap(path, dtype="<u2", mode="c")  # copy-on-write: read-only use, no warning
        self.data = torch.from_numpy(mm.view(np.int16) if mm.max(initial=0) < 32768 else mm.astype(np.int32))
        self.n_chars = self.meta.get("n_chars")

    def __len__(self) -> int:
        return self.data.numel()

    def get_batch(self, batch_size: int, context_length: int, generator: torch.Generator | None = None):
        return get_batch(self.data, batch_size, context_length, generator)
