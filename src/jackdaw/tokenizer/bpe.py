"""Stage B: byte-level Byte Pair Encoding (BPE), implemented from scratch.

What it does
    Learns a vocabulary of frequent multi-character pieces ("th", "the", " and",
    "ing") from the training text, then encodes text as a sequence of those pieces.

        character tokenizer:   "the cat"  ->  t | h | e | ␣ | c | a | t        7 tokens
        BPE (learned merges):  "the cat"  ->  the | ␣cat                       2 tokens

Why it exists
    A Transformer's cost grows with sequence length, and its context window is
    measured in tokens. If a token covers ~3 characters instead of 1, the same
    128-token window sees ~3x more text, and each prediction is about a more
    meaningful unit. The price is a larger vocabulary (bigger embedding and
    output layers) and fewer training tokens from the same text.

The algorithm (Sennrich et al., 2016; byte-level variant as in GPT-2)
    Training:
      1. Start from the 256 possible byte values. Every string is a sequence of
         UTF-8 bytes, so ANY text can be encoded. There is no unknown character;
         an unseen symbol such as "漢" simply becomes its 3 bytes. This is how
         byte-level BPE "handles unknown characters".
      2. Count every adjacent pair of tokens in the training data.
      3. Merge the most frequent pair (a, b) into a new token ab; record it.
      4. Repeat 2-3 until the vocabulary reaches the requested size.

    Worked example on the "words" {"hug": 10, "pug": 5, "hugs": 5}:
        pair counts: (h,u)=15  (u,g)=20  (p,u)=5  (g,s)=5
        merge 1: (u,g) -> "ug"     words: h ug, p ug, h ug s
        pair counts: (h,ug)=15  (p,ug)=5  (ug,s)=5
        merge 2: (h,ug) -> "hug"   words: hug, p ug, hug s
    The merge list, in order, IS the tokenizer.

    Encoding a new string: split it into bytes, then repeatedly apply the
    *earliest-learned* merge that is present, until no learned merge applies.
    Applying merges in training order reproduces exactly how training
    segmented the text.

Pre-tokenization
    Before BPE, text is split into chunks with a regular expression (words with
    their leading space, numbers, punctuation runs, whitespace), and merges never
    cross a chunk boundary. Without this, frequent cross-word pairs such as
    "e t" (from "the th...") would waste vocabulary on fragments like "e th".
    Note the convention this creates: a word's leading space belongs to it
    (" cat"), so a prompt should end *without* a trailing space.

Token id layout
    0..255                      raw bytes (id == byte value)
    256..256+S-1                special tokens, e.g. <eos>
    256+S..vocab_size-1         merged tokens, in the order they were learned

What can go wrong
    - Training the merges on validation data leaks it: train on the training split only.
    - Decoding an incomplete token sequence can end in the middle of a multi-byte
      character; ``decode`` substitutes U+FFFD (�) instead of crashing.
    - A vocabulary too large for the data produces rare tokens whose embeddings
      are seen only a handful of times during training.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

# Words keep their leading space; English contractions ('s, 't, 'll ...) are split
# off only at the end of a word, so an opening quote in "'said" is NOT read as "'s".
# Every character matches some alternative, so the chunks always re-join to the input.
DEFAULT_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)(?![^\W\d_])"   # contraction at end of a word
    r"| ?[^\W\d_]+"                       # letters (any script), optional leading space
    r"| ?\d+"                             # digits
    r"| ?(?:[^\s\w]|_)+"                  # punctuation / symbols
    r"|\s+(?!\S)"                         # whitespace not followed by a word...
    r"|\s+"                               # ...or trailing whitespace
)
N_BYTES = 256
DEFAULT_SPECIAL_TOKENS = ("<eos>",)


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` (left to right) with ``new_id``.

    merge_pair([1, 2, 3, 1, 2], (1, 2), 9) -> [9, 3, 9]
    """
    out, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]], special_tokens=DEFAULT_SPECIAL_TOKENS,
                 pattern: str = DEFAULT_PATTERN, metadata: dict | None = None):
        self.special_tokens = list(special_tokens)
        self.merges = [tuple(m) for m in merges]
        self.pattern = pattern
        self.metadata = dict(metadata or {})
        self._regex = re.compile(pattern)
        self.n_base = N_BYTES + len(self.special_tokens)  # id of the first merged token
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}

        # id -> bytes, for decoding
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(N_BYTES)}
        self.special_ids: dict[str, int] = {}
        for k, tok in enumerate(self.special_tokens):
            self.vocab[N_BYTES + k] = tok.encode("utf-8")
            self.special_ids[tok] = N_BYTES + k
        for rank, (a, b) in enumerate(self.merges):
            if a not in self.vocab or b not in self.vocab or a in self.special_ids.values() or b in self.special_ids.values():
                raise ValueError(f"merge {rank} {(a, b)} refers to an unknown or special token")
            self.vocab[self.n_base + rank] = self.vocab[a] + self.vocab[b]
        self.eos_id = self.special_ids.get("<eos>")
        self.unk_id = None  # byte-level: nothing is ever unknown
        self._special_regex = (re.compile("(" + "|".join(re.escape(t) for t in self.special_tokens) + ")")
                               if self.special_tokens else None)
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return self.n_base + len(self.merges)

    # ---- training ------------------------------------------------------
    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens=DEFAULT_SPECIAL_TOKENS,
              pattern: str = DEFAULT_PATTERN, min_frequency: int = 2,
              progress: Callable[[int, tuple[int, int], int], None] | None = None) -> "BPETokenizer":
        """Learn ``vocab_size - 256 - len(special_tokens)`` merges from ``text``.

        Efficient version of the textbook loop. Rather than recounting all pairs
        after every merge, it keeps (a) pair counts, (b) for each pair the set of
        distinct chunks containing it, and (c) a max-heap of counts. A merge only
        touches the chunks that contain the merged pair. Ties between equally
        frequent pairs are broken by the smallest (a, b), so training is fully
        deterministic. A test checks this against a slow, obvious implementation.
        """
        n_base = N_BYTES + len(special_tokens)
        n_merges = vocab_size - n_base
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {n_base} (256 bytes + {len(special_tokens)} special)")

        # stream the chunks into the counter: no list of millions of strings in memory
        chunk_counts = Counter(m.group(0) for m in re.finditer(pattern, text))
        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                where[pair].add(wi)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        while len(merges) < n_merges:
            best = None
            while heap:  # pop until we find an entry whose count is still current
                neg_count, pair = heapq.heappop(heap)
                if pair_counts.get(pair, 0) == -neg_count:
                    best, count = pair, -neg_count
                    break
            if best is None or count < min_frequency:
                break  # nothing left worth merging
            new_id = n_base + len(merges)
            merges.append(best)
            changed: set[tuple[int, int]] = set()
            for wi in where.pop(best):
                old = words[wi]
                new = merge_pair(old, best, new_id)
                if len(new) == len(old):
                    continue  # stale index entry: this chunk no longer contains the pair
                f = freqs[wi]
                for p in zip(old, old[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                for p in zip(new, new[1:]):
                    pair_counts[p] += f
                    changed.add(p)
                    where[p].add(wi)
                words[wi] = new
            for p in changed:
                c = pair_counts[p]
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                else:
                    pair_counts.pop(p, None)
            if progress is not None:
                progress(len(merges), best, count)

        metadata = {
            "train_chars": len(text),
            "train_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "requested_vocab_size": vocab_size,
            "min_frequency": min_frequency,
        }
        return cls(merges, special_tokens, pattern, metadata)

    # ---- encode / decode ----------------------------------------------
    def pretokenize(self, text: str) -> list[str]:
        return self._regex.findall(text)

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # the adjacent pair that was learned earliest
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            rank = self.ranks.get(best)
            if rank is None:
                break
            ids = merge_pair(ids, best, self.n_base + rank)
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._regex.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text: str, add_eos: bool = False, allow_special: bool = False) -> list[int]:
        """Text -> token ids.

        allow_special=False (default): a literal "<eos>" in the text is encoded as
            ordinary bytes, so untrusted text can never inject control tokens.
        allow_special=True: literal special-token strings become their special ids.
        """
        if allow_special and self._special_regex is not None:
            ids = []
            for part in self._special_regex.split(text):
                if part in self.special_ids:
                    ids.append(self.special_ids[part])
                elif part:
                    ids.extend(self._encode_ordinary(part))
        else:
            ids = self._encode_ordinary(text)
        if add_eos:
            if self.eos_id is None:
                raise ValueError("tokenizer has no <eos> token")
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for i in ids:
            if i not in self.vocab:
                raise ValueError(f"token id {i} is outside the vocabulary (size {self.vocab_size})")
            if skip_special_tokens and N_BYTES <= i < self.n_base:
                continue
            parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        """Readable form of one token, e.g. ' the' -> '␣the', for inspection."""
        return self.vocab[i].decode("utf-8", errors="replace").replace(" ", "␣").replace("\n", "↵")

    # ---- diagnostics ---------------------------------------------------
    def stats(self, text: str) -> dict[str, float]:
        ids = self.encode(text)
        n_bytes = len(text.encode("utf-8"))
        return {
            "vocab_size": self.vocab_size,
            "n_chars": len(text),
            "n_tokens": len(ids),
            "chars_per_token": len(text) / max(1, len(ids)),
            "bytes_per_token": n_bytes / max(1, len(ids)),
            "vocab_used_fraction": len(set(ids)) / self.vocab_size,
            "unk_rate": 0.0,
        }

    # ---- persistence ---------------------------------------------------
    def to_dict(self) -> dict:
        return {"type": "bpe", "version": 1, "pattern": self.pattern, "special_tokens": self.special_tokens,
                "merges": [list(m) for m in self.merges], "metadata": self.metadata}

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizer":
        if d.get("type") != "bpe":
            raise ValueError(f"not a BPE tokenizer config: type={d.get('type')!r}")
        return cls([tuple(m) for m in d["merges"]], d["special_tokens"], d["pattern"], d.get("metadata"))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, BPETokenizer) and self.merges == other.merges
                and self.special_tokens == other.special_tokens and self.pattern == other.pattern)
