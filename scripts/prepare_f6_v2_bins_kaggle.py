#!/usr/bin/env python3
"""Reconstruct exact F6 V2 train.bin and val.bin from Kaggle JSONL inputs and verify hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from array import array
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jackdaw.tokenizer import load_tokenizer
from jackdaw.training.data_sources import save_tokens

EXPECTED = {
    "train": {
        "n_documents": 156956,
        "n_tokens": 123690932,
        "bin_sha256": "a20292f07e806774dd96841488d1d7c68642119012e7b29aa14eb42d37f35fa4",
    },
    "val": {
        "n_documents": 1601,
        "n_tokens": 1235017,
        "bin_sha256": "005f021956044810746e7d99923de099cc96c870ad6d20116dd6e2b607c35d85",
    },
}
EXPECTED_TOKENIZER_SHA256 = "f993c3f42ca32e7171531580c105c6dc7785901f4664d3c531a6b9c839a4e24b"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_split(jsonl_path: Path, bin_path: Path, tokenizer, split_name: str) -> None:
    ids = array("H")
    n_docs = 0
    n_chars = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line)["text"]
            n_docs += 1
            n_chars += len(text)
            ids.extend(tokenizer.encode(text, add_eos=True))

    arr = np.frombuffer(ids, dtype=np.uint16)
    save_tokens(
        bin_path,
        arr,
        {
            "tokenizer": "experiments/tokenizers/finch_chat_v1_4096_f6v2/tokenizer.json",
            "tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
            "n_documents": n_docs,
            "n_chars": n_chars,
            "n_tokens": int(len(arr)),
        },
    )
    actual_sha = sha256_file(bin_path)
    exp = EXPECTED[split_name]
    assert n_docs == exp["n_documents"], f"{split_name}: n_documents {n_docs} != {exp['n_documents']}"
    assert len(arr) == exp["n_tokens"], f"{split_name}: n_tokens {len(arr)} != {exp['n_tokens']}"
    assert actual_sha == exp["bin_sha256"], f"{split_name}: bin_sha256 {actual_sha} != {exp['bin_sha256']}"
    print(f"{split_name}.bin OK: docs={n_docs:,} tokens={len(arr):,} sha256={actual_sha}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/kaggle/input/datasets/barokmulatu/finch-f6-v2-training-data")
    parser.add_argument("--tokenizer", default=str(REPO_ROOT / "experiments/tokenizers/finch_chat_v1_4096_f6v2/tokenizer.json"))
    parser.add_argument("--output-dir", default="/kaggle/working/data/f6_v2_tokens")
    args = parser.parse_args()

    tok_path = Path(args.tokenizer)
    tok_sha = sha256_file(tok_path)
    assert tok_sha == EXPECTED_TOKENIZER_SHA256, f"Tokenizer SHA-256 mismatch: {tok_sha}"
    tokenizer = load_tokenizer(tok_path)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    build_split(in_dir / "train.jsonl", out_dir / "train.bin", tokenizer, "train")
    build_split(in_dir / "val.jsonl", out_dir / "val.bin", tokenizer, "val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
