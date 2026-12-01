"""Tokenizers, all implemented from scratch, plus a small factory.

Every tokenizer exposes the same interface:
    vocab_size, eos_id, unk_id, encode(text, add_eos=False), decode(ids),
    stats(text), to_dict(), save(path), load(path)
so models, training and generation never need to know which one is in use.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from jackdaw.tokenizer.bpe import BPETokenizer
from jackdaw.tokenizer.character import CharTokenizer

_TYPES = {"character": CharTokenizer, "bpe": BPETokenizer}


def tokenizer_from_dict(d: dict):
    kind = d.get("type")
    if kind not in _TYPES:
        raise ValueError(f"Unknown tokenizer type {kind!r}")
    return _TYPES[kind].from_dict(d)


def load_tokenizer(path: str | Path):
    return tokenizer_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_tokenizer(tok_cfg: dict, train_text: str, path: str | Path | None = None, log=print):
    """Create the tokenizer described by a config's ``tokenizer`` section.

    character: always rebuilt from the training text (instant).
    bpe:       loaded from ``path`` if it exists, otherwise trained and saved there.
               A loaded BPE tokenizer must have been trained on exactly this
               training text (SHA-256 check) and with the configured vocab size;
               a stale tokenizer file is an error, never silently used.
    """
    kind = tok_cfg["type"]
    if kind == "character":
        return CharTokenizer.train(train_text, tok_cfg.get("special_tokens", ["<unk>", "<eos>"]))
    if kind != "bpe":
        raise ValueError(f"Unknown tokenizer type {kind!r}")

    specials = tok_cfg.get("special_tokens", ["<eos>"])
    train_sha = hashlib.sha256(train_text.encode("utf-8")).hexdigest()
    if path is not None and Path(path).exists():
        tok = BPETokenizer.load(path)
        if tok.metadata.get("train_sha256") != train_sha:
            raise ValueError(f"{path} was trained on different text; delete it or retrain with scripts/train_tokenizer.py")
        if tok.metadata.get("requested_vocab_size") != tok_cfg["vocab_size"] or tok.special_tokens != list(specials):
            raise ValueError(f"{path} does not match the configured vocab_size / special tokens")
        log(f"loaded BPE tokenizer from {path} (vocab {tok.vocab_size})")
        return tok
    log(f"training BPE tokenizer (vocab {tok_cfg['vocab_size']}) on {len(train_text):,} characters ...")
    tok = BPETokenizer.train(train_text, tok_cfg["vocab_size"], specials,
                             min_frequency=tok_cfg.get("min_frequency", 2))
    if path is not None:
        tok.save(path)
        log(f"saved BPE tokenizer to {path}")
    return tok


__all__ = ["BPETokenizer", "CharTokenizer", "build_tokenizer", "load_tokenizer", "tokenizer_from_dict"]
