import pytest

from jackdaw.tokenizer import CharTokenizer


def test_vocabulary_is_specials_then_sorted_unique_chars():
    tok = CharTokenizer.train("banana!")
    assert tok.itos == ["<unk>", "<eos>", "!", "a", "b", "n"]
    assert tok.vocab_size == 6
    assert tok.stoi["a"] == 3


def test_roundtrip(tokenizer, sample_text):
    ids = tokenizer.encode(sample_text)
    assert len(ids) == len(sample_text)
    assert tokenizer.decode(ids) == sample_text


def test_unknown_characters_map_to_unk():
    tok = CharTokenizer.train("abc")
    ids = tok.encode("abz")
    assert ids[-1] == tok.unk_id
    assert tok.decode(ids) == "ab<unk>"
    assert tok.decode(ids, skip_special_tokens=True) == "ab"


def test_literal_special_token_text_is_not_a_special_token():
    tok = CharTokenizer.train("<unk> text")
    ids = tok.encode("<unk>")
    assert len(ids) == 5 and tok.unk_id not in ids


def test_eos_is_only_added_on_request():
    tok = CharTokenizer.train("abc")
    assert tok.eos_id not in tok.encode("abc")
    assert tok.encode("abc", add_eos=True)[-1] == tok.eos_id


def test_decode_rejects_out_of_range_ids():
    tok = CharTokenizer.train("abc")
    with pytest.raises(ValueError):
        tok.decode([999])


def test_save_and_load(tmp_path, tokenizer, sample_text):
    path = tmp_path / "tok.json"
    tokenizer.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded == tokenizer
    assert loaded.encode(sample_text) == tokenizer.encode(sample_text)


def test_stats_report_compression_and_unk_rate():
    tok = CharTokenizer.train("aaab")
    s = tok.stats("abcd")
    assert s["chars_per_token"] == 1.0
    assert s["unk_rate"] == 0.5
    assert s["vocab_size"] == 4
