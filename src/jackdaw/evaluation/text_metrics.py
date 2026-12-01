"""Measures for evaluating trained models: full validation loss and surface statistics of generated text.

full_validation_loss
    Scores EVERY validation token exactly once, using consecutive non-overlapping
    windows of the model's context length (128 for bigram models, whose context is
    irrelevant). Returns loss per token and bits per character:
        bits/char = (sum of per-token losses in nats) / ln 2 / (number of characters)
    which can be compared across tokenizers.

TrainingTextIndex.measure(text)
    word_validity  share of words that occur somewhere in the training text
    distinct_2     unique word pairs / all word pairs (1.0 = no repetition)
    copy_8gram     share of 8-word sequences that occur verbatim in the training text
    longest_copy   longest run of consecutive words found verbatim in the training text
    These describe the FORM of text (spelling, repetition, memorisation). They say
    nothing about meaning, and good values are not evidence of understanding.
"""

from __future__ import annotations

import math
import re

import torch

WORD_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")


def words_of(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


class TrainingTextIndex:
    def __init__(self, train_text: str):
        self.words = words_of(train_text)
        self.vocab = set(self.words)
        self.eight_grams = {tuple(self.words[i:i + 8]) for i in range(len(self.words) - 7)}
        self.joined = " " + " ".join(self.words) + " "

    def occurs(self, phrase: list[str]) -> bool:
        return (" " + " ".join(phrase) + " ") in self.joined

    def measure(self, text: str) -> dict:
        w = words_of(text)
        pairs = list(zip(w, w[1:]))
        eights = [tuple(w[i:i + 8]) for i in range(len(w) - 7)]
        longest = 0
        for i in range(len(w)):  # only try to beat the current record, so each start costs few searches
            n = longest + 1
            while i + n <= len(w) and self.occurs(w[i:i + n]):
                longest = n
                n += 1
        return {
            "words": len(w),
            "word_validity": sum(x in self.vocab for x in w) / max(1, len(w)),
            "distinct_2": len(set(pairs)) / max(1, len(pairs)),
            "copy_8gram": sum(e in self.eight_grams for e in eights) / max(1, len(eights)),
            "longest_copy": longest,
        }


@torch.no_grad()
def full_validation_loss(model, tokenizer, val_text: str) -> dict:
    was_training = model.training
    model.eval()
    ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    ctx = model.context_length if model.context_length and model.context_length > 1 else 128
    total_nats, total_tokens = 0.0, 0
    for start in range(0, len(ids) - 1, ctx):
        y = ids[start + 1:start + ctx + 1]
        x = ids[start:start + len(y)]
        _, loss = model(x.unsqueeze(0), y.unsqueeze(0))
        total_nats += loss.item() * len(y)
        total_tokens += len(y)
    model.train(was_training)
    per_token = total_nats / total_tokens
    return {"val_loss_per_token": per_token, "val_tokens_scored": total_tokens,
            "val_bits_per_char": total_nats / math.log(2) / len(val_text), "val_perplexity": math.exp(per_token)}
