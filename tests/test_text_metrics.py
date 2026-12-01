import math

from jackdaw.evaluation.text_metrics import TrainingTextIndex, full_validation_loss, words_of
from jackdaw.models.bigram import BigramLanguageModel
from jackdaw.tokenizer import CharTokenizer

TRAIN = "the cat sat on the mat and the dog sat on the log while it rained all day long"


def test_words_of():
    assert words_of("It's the Cat, isn't it?") == ["it's", "the", "cat", "isn't", "it"]


def test_measure_detects_copying_validity_and_repetition():
    idx = TrainingTextIndex(TRAIN)
    copied = idx.measure("the dog sat on the log while it rained")
    assert copied["copy_8gram"] == 1.0 and copied["longest_copy"] == 9 and copied["word_validity"] == 1.0
    novel = idx.measure("the log sat on a cat")
    assert novel["copy_8gram"] == 0.0 and novel["longest_copy"] <= 3
    assert novel["word_validity"] == 5 / 6  # "a" never occurs in TRAIN
    loop = idx.measure("the cat the cat the cat the cat")
    assert loop["distinct_2"] == 2 / 7


def test_full_validation_loss_for_uniform_model_is_log_v():
    tok = CharTokenizer.train(TRAIN)
    model = BigramLanguageModel(tok.vocab_size, init_std=0.0)  # all logits 0 -> uniform predictions
    r = full_validation_loss(model, tok, TRAIN * 3)
    assert abs(r["val_loss_per_token"] - math.log(tok.vocab_size)) < 1e-5
    assert r["val_tokens_scored"] == len(TRAIN * 3) - 1  # every token except the first is scored once
    expected_bpc = math.log(tok.vocab_size) / math.log(2) * (len(TRAIN * 3) - 1) / len(TRAIN * 3)
    assert abs(r["val_bits_per_char"] - expected_bpc) < 1e-5
    assert model.training  # training mode restored
