import pytest
import torch

from jackdaw.data.batching import get_batch
from jackdaw.data.cleaning import (clean_book, deduplicate, normalize_characters, split_paragraphs,
                                   strip_gutenberg_boilerplate)

RAW = (
    "﻿The Project Gutenberg eBook of Test\r\nlicence text\r\n"
    "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\r\n\r\n"
    "[Illustration:\r\n\r\nA PICTURE ]\r\n\r\n"
    "CHAPTER I.\r\n\r\n"
    "“It is _very_ well,” said\r\nshe — smiling.\r\n\r\n"
    "* * * * *\r\n\r\n"
    "Second paragraph.\r\n"
    "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\r\nmore licence\r\n"
)


def test_boilerplate_is_removed():
    body = strip_gutenberg_boilerplate(RAW.replace("\r\n", "\n"))
    assert "licence" not in body and "START OF" not in body and "END OF" not in body


def test_missing_markers_raise():
    with pytest.raises(ValueError):
        strip_gutenberg_boilerplate("no markers here")


def test_normalization_maps_quotes_and_dashes():
    assert normalize_characters("“Hi” ‘x’ a—b\r\n") == "\"Hi\" 'x' a--b\n"


def test_clean_book_unwraps_and_strips_noise():
    paragraphs = clean_book(RAW)
    assert paragraphs == ["CHAPTER I.", "\"It is very well,\" said she -- smiling.", "Second paragraph."]


def test_deduplicate_removes_long_repeats_across_books():
    long_p = "x" * 100
    seen: set[str] = set()
    kept1, removed1 = deduplicate([long_p, "Yes.", "Yes."], seen)
    kept2, removed2 = deduplicate([long_p, "new " * 30], seen)
    assert removed1 == 0 and kept1 == [long_p, "Yes.", "Yes."]  # short repeats are kept
    assert removed2 == 1 and long_p not in kept2


def test_split_is_contiguous_and_disjoint():
    paragraphs = [f"p{i}" for i in range(20)]
    train, val = split_paragraphs(paragraphs, 0.1)
    assert train == paragraphs[:18] and val == paragraphs[18:]
    assert not set(train) & set(val)


def test_batch_shapes_and_shift():
    data = torch.arange(100)
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(data, batch_size=4, context_length=10, generator=g)
    assert x.shape == y.shape == (4, 10)
    assert x.dtype == torch.long
    assert torch.equal(y[:, :-1], x[:, 1:])  # y is x shifted by one position
    assert torch.equal(y, x + 1)            # with arange data, target is literally the next number


def test_batch_never_reads_past_the_end():
    data = torch.arange(12)
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        x, y = get_batch(data, 8, 11, g)
        assert y.max().item() <= 11


def test_batch_is_reproducible_with_seed():
    data = torch.arange(1000)
    a = get_batch(data, 4, 8, torch.Generator().manual_seed(5))
    b = get_batch(data, 4, 8, torch.Generator().manual_seed(5))
    assert torch.equal(a[0], b[0])
