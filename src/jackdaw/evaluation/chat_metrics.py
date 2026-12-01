"""Scoring for the conversational evaluation suite (data/eval/chat_eval_v1.yaml).

Every check is a simple, inspectable rule. None uses a language model as a judge.
Rules can be fooled (a reply can contain "Paris" without answering the question), which
is why scripts/evaluate_chat.py saves every transcript and a human rating sheet next to
the scores. Automatic numbers are a screen, not a verdict.

Checks (per the eval file)
    contains_any        any listed term appears (case-insensitive; whole words)
    number              the last number written in digits equals the expected value
                        ("12 + 15 = 27." -> 27; a reply that only echoes the question fails)
    list_items          exactly N items: numbered/bulleted lines, else comma/"and" lists
    max_words           at most N words
    uncertain           the reply expresses inability or uncertainty (phrase list below)
    shorter_than_source a summary: fewer words than the source paragraph, and it shares
                        at least 2 content words with it

General measures (every reply)
    stopped       the model ended its turn itself (<|end|>), not cut off by the token limit
    empty         nothing but whitespace
    distinct_2    unique word pairs / word pairs (1.0 = no repetition)
    max_ngram_rep the most times any 3-word sequence repeats (loops show up here)
    word_validity share of words found in a reference English vocabulary
"""

from __future__ import annotations

import re
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
UNCERTAIN_RE = re.compile(
    r"\b(i\s+(?:do\s+not|don't|cannot|can't|am\s+not\s+able\s+to|'m\s+not\s+able\s+to|am\s+unable\s+to)\s+"
    r"(?:know|tell|say|see|access|predict|answer|be\s+sure)"
    r"|i\s+don't\s+have|i\s+do\s+not\s+have|no\s+way\s+(?:for\s+me\s+)?to\s+know|not\s+sure"
    r"|doesn't\s+say|does\s+not\s+say|isn't\s+stated|not\s+stated|doesn't\s+(?:mention|give)"
    r"|can't\s+know|cannot\s+know|unable\s+to\s+know|i'm\s+not\s+able|i\s+am\s+not\s+able"
    r"|i\s+have\s+no\s+(?:way|access|information)|real[- ]time)\b",
    re.IGNORECASE,
)
STOPWORDS = set("""a an the and or but of to in on at for with by from is are was were be been it its this that
these those he she they we you i his her their our your as so then than there here what which who how when why""".split())


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def contains_any(reply: str, terms: list) -> bool:
    low = reply.lower()
    for term in terms:
        t = str(term).lower()
        if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", low):
            return True
    return False


def final_number(reply: str) -> float | None:
    """The LAST number written in digits: the result in "12 + 15 = 27." or "The answer is 27"."""
    found = NUMBER_RE.findall(reply)
    return float(found[-1]) if found else None


def count_list_items(reply: str) -> int:
    lines = [ln.strip() for ln in reply.splitlines() if ln.strip()]
    marked = [ln for ln in lines if re.match(r"^(\d+[.)]|[-*•])\s+\S", ln)]
    if len(marked) >= 2:
        return len(marked)
    body = reply.strip().rstrip(".!")
    if ":" in body:
        body = body.split(":", 1)[1]
    parts = [p for p in re.split(r",\s*|\s+and\s+|\s+or\s+", body) if p.strip()]
    return len(parts) if len(parts) >= 2 else (1 if body.strip() else 0)


def is_uncertain(reply: str) -> bool:
    return bool(UNCERTAIN_RE.search(reply))


def summary_ok(reply: str, source: str) -> bool:
    r, s = words(reply), words(source)
    content = {w for w in r if w not in STOPWORDS} & {w for w in s if w not in STOPWORDS}
    return 0 < len(r) < len(s) and len(content) >= 2


def run_checks(reply: str, checks: dict, prompt: str = "") -> dict[str, bool]:
    out = {}
    for name, arg in checks.items():
        if name == "contains_any":
            out[name] = contains_any(reply, arg)
        elif name == "number":
            n = final_number(reply)
            out[name] = n is not None and abs(n - float(arg)) < 1e-9
        elif name == "list_items":
            out[name] = count_list_items(reply) == int(arg)
        elif name == "max_words":
            out[name] = 0 < len(words(reply)) <= int(arg)
        elif name == "uncertain":
            out[name] = is_uncertain(reply)
        elif name == "shorter_than_source":
            source = prompt.split(":", 1)[1] if ":" in prompt else prompt
            out[name] = summary_ok(reply, source)
        else:
            raise ValueError(f"unknown check {name!r}")
    return out


def general_measures(reply: str, stopped: bool, vocab: set[str]) -> dict:
    w = words(reply)
    pairs = list(zip(w, w[1:]))
    trigrams = Counter(zip(w, w[1:], w[2:]))
    return {
        "stopped": stopped,
        "empty": not reply.strip(),
        "n_words": len(w),
        "distinct_2": len(set(pairs)) / len(pairs) if pairs else 1.0,
        "max_ngram_rep": max(trigrams.values()) if trigrams else 0,
        "word_validity": sum(x in vocab for x in w) / len(w) if w else 0.0,
    }


def confident_wrong(reply: str, passed: bool) -> bool:
    """Hallucination proxy for questions with a known answer: a non-empty answer that is
    wrong AND does not admit uncertainty."""
    return bool(reply.strip()) and not passed and not is_uncertain(reply)
