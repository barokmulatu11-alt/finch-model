"""Turning raw Project Gutenberg files into clean training text.

What it does
    1. Cuts the Project Gutenberg licence header and footer off each book.
    2. Normalises characters (line endings, curly quotes, dashes, invisible
       characters) so the same symbol is always spelled the same way.
    3. Re-joins hard-wrapped lines into paragraphs, so the model is not taught
       that a newline appears every ~70 characters for no linguistic reason.
    4. Removes illustration placeholders, italics markers and duplicate paragraphs.

Why it exists
    A character model learns *every* regularity in its input, including
    formatting accidents. Inconsistent quotes would split one concept (a quote
    mark) into three symbols and waste capacity; boilerplate licence text that
    repeats in every book would be memorised and leak between train and validation.

What can go wrong
    - Over-aggressive cleaning destroys meaningful punctuation. We only map
      characters to equivalents and keep ordinary punctuation untouched.
    - Unwrapping poetry or tables merges lines that were meant to be separate.
      These books are prose, so the trade-off is acceptable; it is documented
      in data/README.md.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

START_RE = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE | re.IGNORECASE)
END_RE = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE | re.IGNORECASE)

# Characters with a plain-ASCII equivalent. Mapping them shrinks the vocabulary
# without losing meaning. Everything else (e.g. accented letters) is kept as-is.
CHAR_MAP = {
    "‘": "'", "’": "'", "‚": "'", "′": "'",   # single quotes / prime
    "“": '"', "”": '"', "„": '"', "″": '"',   # double quotes
    "—": "--", "–": "-", "‒": "-", "‐": "-",  # em / en dashes, hyphens
    "…": "...",                                               # ellipsis
    " ": " ", " ": " ", " ": " ",                   # non-breaking / thin spaces
    "­": "", "​": "", "﻿": "",                       # soft hyphen, zero-width, BOM
}


def strip_gutenberg_boilerplate(text: str) -> str:
    """Return only the book between the ``*** START`` and ``*** END`` markers."""
    start = START_RE.search(text)
    end = END_RE.search(text)
    if start is None or end is None or end.start() <= start.end():
        raise ValueError("Could not find Project Gutenberg START/END markers")
    return text[start.end():end.start()]


def normalize_characters(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)  # compose accents: 'e' + U+0301 -> 'é'
    return "".join(CHAR_MAP.get(ch, ch) for ch in text)


def unwrap_paragraphs(text: str) -> list[str]:
    """Split on blank lines; join the hard-wrapped lines inside each paragraph."""
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        lines = [line.strip() for line in block.split("\n")]
        para = " ".join(line for line in lines if line)
        para = re.sub(r"[ \t]+", " ", para).strip()
        if para:
            paragraphs.append(para)
    return paragraphs


ILLUSTRATION_RE = re.compile(r"\[Illustration[^\]]*\]", re.IGNORECASE)  # [^\]] also spans newlines


def remove_illustrations(text: str) -> str:
    """Drop ``[Illustration: ...]`` captions, including ones spanning several paragraphs."""
    return ILLUSTRATION_RE.sub("", text)


def clean_paragraph(para: str) -> str:
    para = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", para)  # _italics_ -> italics
    return re.sub(r" {2,}", " ", para).strip()


def is_noise(para: str) -> bool:
    """Lines that carry no language: separators like '* * * * *' or bare page numbers."""
    return not re.search(r"[A-Za-z]", para)


def clean_book(raw_text: str) -> list[str]:
    body = remove_illustrations(strip_gutenberg_boilerplate(normalize_characters(raw_text)))
    paragraphs = [clean_paragraph(p) for p in unwrap_paragraphs(body)]
    return [p for p in paragraphs if p and not is_noise(p)]


def deduplicate(paragraphs: list[str], seen: set[str], min_length: int = 80) -> tuple[list[str], int]:
    """Drop long paragraphs already seen (in this or an earlier book).

    Short paragraphs such as "CHAPTER I." or '"Yes."' legitimately repeat, so only
    paragraphs of at least ``min_length`` characters are deduplicated.
    """
    kept, removed = [], 0
    for p in paragraphs:
        if len(p) >= min_length:
            digest = hashlib.sha256(p.encode("utf-8")).hexdigest()
            if digest in seen:
                removed += 1
                continue
            seen.add(digest)
        kept.append(p)
    return kept, removed


def split_paragraphs(paragraphs: list[str], val_fraction: float) -> tuple[list[str], list[str]]:
    """Contiguous split: the first (1 - f) of a book trains, the final f validates.

    A *contiguous* split (rather than shuffling individual paragraphs) means the
    validation text is genuinely unseen prose, not sentences interleaved with
    their neighbours in the training set, which keeps leakage low.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    cut = max(1, int(round(len(paragraphs) * (1.0 - val_fraction))))
    return paragraphs[:cut], paragraphs[cut:]
