import random
import re
from collections import Counter

import pytest

from jackdaw.tokenizer import BPETokenizer, build_tokenizer, load_tokenizer, tokenizer_from_dict
from jackdaw.tokenizer.bpe import DEFAULT_PATTERN, merge_pair


# ---- slow, obviously-correct reference implementations ------------------
def naive_train(text, n_merges, n_base, pattern=DEFAULT_PATTERN):
    """Textbook BPE: recount every pair after every merge."""
    words = Counter(tuple(c.encode("utf-8")) for c in re.findall(pattern, text))
    words = {tuple(w): f for w, f in words.items()}
    merges = []
    for k in range(n_merges):
        counts = Counter()
        for w, f in words.items():
            for p in zip(w, w[1:]):
                counts[p] += f
        if not counts:
            break
        best_count = max(counts.values())
        if best_count < 2:
            break
        best = min(p for p, c in counts.items() if c == best_count)  # same tie-break as the fast version
        merges.append(best)
        new = {}
        for w, f in words.items():
            nw = tuple(merge_pair(list(w), best, n_base + k))
            new[nw] = new.get(nw, 0) + f
        words = new
    return merges


def naive_encode(tok, text):
    ids = []
    for chunk in re.findall(tok.pattern, text):
        seq = list(chunk.encode("utf-8"))
        for rank, pair in enumerate(tok.merges):  # apply every merge in training order
            seq = merge_pair(seq, pair, tok.n_base + rank)
        ids.extend(seq)
    return ids


@pytest.fixture(scope="module")
def corpus():
    words = ("the cat sat on the mat and the dog ate the hat while a bat sang that "
             "it was a truth universally acknowledged that she didn't want 'said' things").split()
    rng = random.Random(0)
    return " ".join(rng.choice(words) for _ in range(3000)) + "\n\nThe END. 1813, 2026!\n"


@pytest.fixture(scope="module")
def tok(corpus):
    return BPETokenizer.train(corpus, vocab_size=257 + 60)


# ---- tests ---------------------------------------------------------------
def test_merge_pair():
    assert merge_pair([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert merge_pair([1, 1, 1], (1, 1), 9) == [9, 1]  # non-overlapping, left to right


def test_docstring_worked_example():
    text = " ".join(["hug"] * 10 + ["pug"] * 5 + ["hugs"] * 5)
    tok = BPETokenizer.train(text, vocab_size=257 + 3)
    # chunks are " hug" etc. (leading space), so the first merges involve the space too;
    # check the two merges from the docstring are learned and in the right order
    ug = (ord("u"), ord("g"))
    assert tok.merges[0] == ug
    hug = (ord("h"), tok.n_base + 0)
    assert hug in tok.merges[1:]


@pytest.mark.parametrize("n_merges", [1, 10, 60])
def test_fast_training_matches_naive_reference(corpus, n_merges):
    fast = BPETokenizer.train(corpus, vocab_size=257 + n_merges)
    assert fast.merges == naive_train(corpus, n_merges, n_base=257)


def test_encoding_matches_naive_reference(tok, corpus):
    sample = corpus[:2000] + " unseen wordz, café 漢字 🙂"
    assert tok.encode(sample) == naive_encode(tok, sample)


def test_vocab_size_and_layout(tok):
    assert tok.vocab_size == 256 + 1 + 60
    assert tok.eos_id == 256
    assert tok.vocab[ord("a")] == b"a"
    for rank, (a, b) in enumerate(tok.merges):
        assert tok.vocab[tok.n_base + rank] == tok.vocab[a] + tok.vocab[b]


def test_vocab_size_too_small_raises():
    with pytest.raises(ValueError):
        BPETokenizer.train("abc", vocab_size=200)


@pytest.mark.parametrize("text", ["", "a", "Hello, world!", "  leading and trailing  ", "tabs\tand\nnewlines\n\n",
                                  "café naïve £5 ½", "漢字かな", "emoji 🙂👍🏽", "under_score __x__", "'Twas didn't 'said'"])
def test_roundtrip_any_text(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_pretokenizer_covers_every_character():
    rng = random.Random(1)
    alphabet = "ab Z9_ \n\t.,'\"-é漢🙂½²"
    for _ in range(300):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert "".join(re.findall(DEFAULT_PATTERN, s)) == s


def test_pretokenizer_examples():
    chunks = re.findall(DEFAULT_PATTERN, "Hello, world! It's 'said' 42 times  ok")
    assert chunks == ["Hello", ",", " world", "!", " It", "'s", " '", "said", "'", " 42", " times", " ", " ok"]


def test_no_unknown_tokens_ever(tok):
    ids = tok.encode("zzz qqq ЖЖЖ")  # characters never seen in training
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert tok.unk_id is None


def test_compression_improves_on_bytes(tok, corpus):
    s = tok.stats(corpus)
    assert s["chars_per_token"] > 2.0
    assert s["unk_rate"] == 0.0


def test_special_tokens(tok):
    text = "end<eos>start"
    plain = tok.encode(text)
    assert tok.eos_id not in plain                       # by default a literal "<eos>" is just text
    assert tok.decode(plain) == text
    special = tok.encode(text, allow_special=True)
    assert special.count(tok.eos_id) == 1
    assert tok.decode(special) == text
    assert tok.decode(special, skip_special_tokens=True) == "endstart"
    assert tok.encode("x", add_eos=True)[-1] == tok.eos_id


def test_decode_partial_utf8_does_not_crash(tok):
    ids = tok.encode("漢")
    assert len(tok.decode(ids[:1])) == 1  # half a character -> one U+FFFD replacement
    with pytest.raises(ValueError):
        tok.decode([10**6])


def test_training_is_deterministic(corpus):
    a = BPETokenizer.train(corpus, vocab_size=300)
    b = BPETokenizer.train(corpus, vocab_size=300)
    assert a.merges == b.merges


def test_save_load_and_factory(tmp_path, tok, corpus):
    path = tmp_path / "bpe.json"
    tok.save(path)
    for loaded in (BPETokenizer.load(path), load_tokenizer(path), tokenizer_from_dict(tok.to_dict())):
        assert loaded == tok
        assert loaded.encode(corpus[:500]) == tok.encode(corpus[:500])


def test_build_tokenizer_trains_then_loads_and_rejects_stale(tmp_path, corpus):
    cfg = {"type": "bpe", "vocab_size": 300, "special_tokens": ["<eos>"]}
    path = tmp_path / "t.json"
    quiet = lambda *_: None  # noqa: E731
    first = build_tokenizer(cfg, corpus, path, log=quiet)
    assert path.exists()
    assert build_tokenizer(cfg, corpus, path, log=quiet) == first
    with pytest.raises(ValueError, match="different text"):
        build_tokenizer(cfg, corpus + "changed", path, log=quiet)
    with pytest.raises(ValueError, match="vocab_size"):
        build_tokenizer({**cfg, "vocab_size": 400}, corpus, path, log=quiet)


def test_min_frequency_stops_early():
    tok = BPETokenizer.train("abcdef", vocab_size=1000)  # every pair occurs once
    assert tok.merges == []
