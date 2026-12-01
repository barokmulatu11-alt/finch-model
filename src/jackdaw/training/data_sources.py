"""Training data for the formats that need a pre-fitted tokenizer.

data.format
    text    (default) handled in experiment.py: a raw text file, tokenizer fitted or loaded there
    tokens  pre-tokenized uint16 streams (scripts/tokenize_corpus.py): language pretraining
    chat    role-tagged conversations in JSONL (scripts/prepare_chat_data.py): packed into
            rows with loss masks on assistant turns (jackdaw/chat/data.py)

For tokens and chat, the tokenizer is loaded from tokenizer.path, and its file must
match tokenizer.sha256 from the config. A tokenizer that changed on disk is an error.
"""

from __future__ import annotations

import json
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jackdaw.chat.data import PackedChatRows
from jackdaw.chat.format import DEFAULT_SYSTEM_PROMPT, ChatFormat
from jackdaw.data.token_store import TokenStream, file_sha256, save_tokens
from jackdaw.tokenizer import load_tokenizer


@dataclass
class DataBundle:
    tokenizer: object
    train: object
    val: object
    info: dict


def load_pinned_tokenizer(tok_cfg: dict, root: Path):
    path = root / tok_cfg["path"]
    actual = file_sha256(path)
    expected = tok_cfg.get("sha256")
    if not expected:
        raise ValueError("tokenizer.sha256 must be set for data.format tokens/chat (pin the exact tokenizer file)")
    if actual.lower() != str(expected).lower():
        raise ValueError(f"{path} has sha256 {actual}, config expects {expected}")
    return load_tokenizer(path)


def read_conversations(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_chat_rows(path: Path, fmt: ChatFormat, context_length: int, system_prompt: str | None, seed: int):
    examples = []
    for conv in read_conversations(path):
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + conv["messages"]
        examples.append(fmt.encode_conversation(messages))
    return PackedChatRows(examples, context_length, fmt.eos_id, fmt.pad_id, seed=seed)


def build_data(cfg: dict, root: Path, log=print) -> DataBundle:
    kind = cfg["data"]["format"]
    tokenizer = load_pinned_tokenizer(cfg["tokenizer"], root)
    T = cfg["training"]["context_length"]
    if kind == "tokens":
        sha = file_sha256(root / cfg["tokenizer"]["path"])
        train = TokenStream(root / cfg["data"]["train_path"], expected_tokenizer_sha256=sha)
        val = TokenStream(root / cfg["data"]["val_path"], expected_tokenizer_sha256=sha)
        info = {"kind": "tokens", "train_tokens": len(train), "val_tokens": len(val),
                "val_chars": val.n_chars, "train_chars": train.n_chars}
        log(f"token streams: train {len(train):,} tokens ({train.n_chars:,} chars) | val {len(val):,} tokens")
        return DataBundle(tokenizer, train, val, info)
    if kind == "jsonl":
        sha = file_sha256(root / cfg["tokenizer"]["path"])
        text_field = cfg["data"].get("text_field", "text")
        add_eos = bool(cfg["data"].get("add_eos", True))
        cache_dir_rel = cfg["data"].get("cache_dir")
        cache_dir = (root / cache_dir_rel) if cache_dir_rel else (root / cfg["paths"]["experiment_dir"] / "token_cache")

        def _load_or_tokenize(split: str, rel_path: str) -> TokenStream:
            src_path = root / rel_path
            src_sha = file_sha256(src_path)
            bin_path = cache_dir / f"{split}.bin"
            meta_path = bin_path.with_suffix(".json")
            if bin_path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("tokenizer_sha256") == sha and meta.get("source_sha256") == src_sha:
                    return TokenStream(bin_path, expected_tokenizer_sha256=sha)
            ids = array("H")
            n_chars = n_docs = 0
            with open(src_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    text = row[text_field]
                    ids.extend(tokenizer.encode(text, add_eos=add_eos))
                    n_chars += len(text)
                    n_docs += 1
            save_tokens(bin_path, np.frombuffer(ids, dtype=np.uint16), {
                "tokenizer": cfg["tokenizer"]["path"],
                "tokenizer_sha256": sha,
                "n_chars": n_chars,
                "n_documents": n_docs,
                "source": rel_path,
                "source_sha256": src_sha,
            })
            return TokenStream(bin_path, expected_tokenizer_sha256=sha)

        train = _load_or_tokenize("train", cfg["data"]["train_path"])
        val = _load_or_tokenize("val", cfg["data"]["val_path"])
        info = {"kind": "jsonl", "train_tokens": len(train), "val_tokens": len(val),
                "val_chars": val.n_chars, "train_chars": train.n_chars}
        log(f"jsonl token streams: train {len(train):,} tokens ({train.n_chars:,} chars) | val {len(val):,} tokens")
        return DataBundle(tokenizer, train, val, info)
    if kind == "chat":
        fmt = ChatFormat(tokenizer)
        system = cfg["data"].get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        train = build_chat_rows(root / cfg["data"]["train_path"], fmt, T, system, seed=cfg["seed"])
        val = build_chat_rows(root / cfg["data"]["val_path"], fmt, T, system, seed=cfg["seed"] + 7)
        info = {"kind": "chat", "system_prompt": system,
                "train_rows": len(train), "train_conversations": train.n_examples,
                "train_dropped_too_long": train.dropped_too_long, "train_target_tokens": train.n_target_tokens,
                "val_rows": len(val), "val_conversations": val.n_examples,
                "val_dropped_too_long": val.dropped_too_long, "val_target_tokens": val.n_target_tokens}
        log(f"chat rows: train {len(train):,} rows / {train.n_examples:,} conversations "
            f"({train.dropped_too_long:,} too long for context {T}) | val {len(val):,} rows")
        return DataBundle(tokenizer, train, val, info)
    raise ValueError(f"unknown data.format {kind!r}")
