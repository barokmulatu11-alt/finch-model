"""Character-level tokenizer, implemented from scratch.

What it does
    Maps every distinct character to an integer id and back.

        vocabulary (itos): ["<unk>", "<eos>", "\\n", " ", "!", ..., "z"]
        "hi"  --encode-->  [stoi["h"], stoi["i"]]  --decode-->  "hi"

Why it exists
    Neural networks operate on numbers, not text. A tokenizer is the fixed,
    reversible translation layer between the two. Characters are the simplest
    possible unit: tiny vocabulary (~90 symbols here), no unknown *words*, but
    long sequences (one token per character). Stage B adds a BPE tokenizer
    that merges frequent character pairs into longer tokens.

Special tokens
    ``<unk>``  stands in for any character not seen in the training text.
               The vocabulary is built from the TRAINING split only; a character
               that appears only in validation becomes ``<unk>`` instead of
               silently extending the vocabulary (which would be data leakage).
    ``<eos>``  end-of-sequence marker, reserved for separating documents.
               Plain ``encode`` never produces it unless ``add_eos=True``.
    Special tokens occupy the lowest ids. Because ``encode`` works one character
    at a time, the literal text "<unk>" in a book is encoded as five ordinary
    characters and can never be confused with the special token.

What can go wrong
    - Building the vocabulary from all data (train + val) leaks information.
    - Changing the vocabulary after training invalidates the model: id 37 would
      mean a different character. Checkpoints therefore store the tokenizer.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_SPECIAL_TOKENS = ("<unk>", "<eos>")


class CharTokenizer:
    def __init__(self, chars: list[str], special_tokens: tuple[str, ...] | list[str] = DEFAULT_SPECIAL_TOKENS):
        if "<unk>" not in special_tokens:
            raise ValueError("special_tokens must include '<unk>'")
        if any(len(c) != 1 for c in chars):
            raise ValueError("chars must be single characters")
        if len(set(chars)) != len(chars):
            raise ValueError("chars must be unique")
        self.special_tokens = list(special_tokens)
        self.chars = list(chars)
        self.itos: list[str] = self.special_tokens + self.chars          # id -> string
        self.stoi: dict[str, int] = {s: i for i, s in enumerate(self.itos)}  # string -> id
        self.unk_id = self.stoi["<unk>"]
        self.eos_id = self.stoi.get("<eos>")

    # ---- construction -------------------------------------------------
    @classmethod
    def train(cls, text: str, special_tokens=DEFAULT_SPECIAL_TOKENS) -> "CharTokenizer":
        """Vocabulary = every distinct character in ``text``, in sorted (code point) order."""
        return cls(sorted(set(text)), special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    # ---- encode / decode ----------------------------------------------
    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        if add_eos:
            if self.eos_id is None:
                raise ValueError("tokenizer has no <eos> token")
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        n_special = len(self.special_tokens)
        out = []
        for i in ids:
            if not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i} is outside the vocabulary (size {self.vocab_size})")
            if i < n_special and skip_special_tokens:
                continue
            out.append(self.itos[i])
        return "".join(out)

    # ---- diagnostics ---------------------------------------------------
    def stats(self, text: str) -> dict[str, float]:
        """Vocabulary size and compression efficiency on ``text``.

        chars_per_token is exactly 1.0 for a character tokenizer; BPE will raise it.
        """
        ids = self.encode(text)
        n_unk = sum(1 for i in ids if i == self.unk_id)
        return {
            "vocab_size": self.vocab_size,
            "n_chars": len(text),
            "n_tokens": len(ids),
            "chars_per_token": len(text) / max(1, len(ids)),
            "bytes_per_token": len(text.encode("utf-8")) / max(1, len(ids)),
            "vocab_used_fraction": len(set(ids)) / self.vocab_size,
            "unk_rate": n_unk / max(1, len(ids)),
        }

    # ---- persistence ---------------------------------------------------
    def to_dict(self) -> dict:
        return {"type": "character", "version": 1, "special_tokens": self.special_tokens, "chars": self.chars}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        if d.get("type") != "character":
            raise ValueError(f"not a character tokenizer config: type={d.get('type')!r}")
        return cls(d["chars"], d["special_tokens"])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CharTokenizer) and self.itos == other.itos
