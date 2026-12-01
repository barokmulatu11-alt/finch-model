"""Tokenize pretrain-wiki-v1 into compact uint16 token streams for stage 1 pretraining.

Usage:
    python scripts/tokenize_corpus.py --tokenizer experiments/tokenizers/bpe_chat_v1/vocab_2048/tokenizer.json

For each split, every article becomes  <tokens of the article text> <eos>  and the
articles are concatenated. <eos> marks a document boundary, so the model learns where
one text ends. Written to data/pretrain_wiki_v1/tokens/<tokenizer name>/<split>.bin
(+ .json sidecar with token and character counts and the tokenizer's SHA-256).

Articles are encoded one at a time into a uint16 array (2 bytes per token), so a ~30M
token corpus needs about 60 MB of memory rather than gigabytes of Python ints.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from array import array
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jackdaw.data.token_store import file_sha256, save_tokens  # noqa: E402
from jackdaw.tokenizer import load_tokenizer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--data-dir", default="data/pretrain_wiki_v1")
    parser.add_argument("--out-dir", default=None, help="Optional output directory (defaults to <data-dir>/tokens/<tokenizer_name>)")
    args = parser.parse_args()
    tok_path = ROOT / args.tokenizer
    tok = load_tokenizer(tok_path)
    tok_sha = file_sha256(tok_path)
    out_dir = (ROOT / args.out_dir) if args.out_dir else (ROOT / args.data_dir / "tokens" / tok_path.parent.name)
    for split in ("train", "val", "test"):
        start = time.perf_counter()
        ids = array("H")
        n_chars = n_docs = 0
        with open(ROOT / args.data_dir / f"{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                text = json.loads(line)["text"]
                ids.extend(tok.encode(text, add_eos=True))
                n_chars += len(text)
                n_docs += 1
        save_tokens(out_dir / f"{split}.bin", np.frombuffer(ids, dtype=np.uint16),
                    {"tokenizer": args.tokenizer, "tokenizer_sha256": tok_sha, "n_chars": n_chars,
                     "n_documents": n_docs, "source": f"{args.data_dir}/{split}.jsonl",
                     "source_sha256": file_sha256(ROOT / args.data_dir / f"{split}.jsonl")})
        print(f"{split}: {n_docs:,} articles, {n_chars:,} chars -> {len(ids):,} tokens "
              f"({n_chars / max(1, len(ids)):.3f} chars/token) in {time.perf_counter() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
