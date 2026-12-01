"""Fixed conversational evaluation suite for Finch 1.1+ and Finch 1.0 baseline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChatEvalPrompt:
    id: str
    category: str
    messages: list[dict[str, str]]
    expects_end_token: bool = True


CHAT_EVAL_SUITE: tuple[ChatEvalPrompt, ...] = (
    ChatEvalPrompt("eval_01", "greeting", [{"role": "user", "content": "Hi"}]),
    ChatEvalPrompt("eval_02", "greeting", [{"role": "user", "content": "Hello!"}]),
    ChatEvalPrompt("eval_03", "direct_question", [{"role": "user", "content": "What is your name?"}]),
    ChatEvalPrompt("eval_04", "direct_question", [{"role": "user", "content": "What is 2 + 2?"}]),
    ChatEvalPrompt("eval_05", "instruction", [{"role": "user", "content": "Say hello in one sentence."}]),
    ChatEvalPrompt("eval_06", "explanation", [{"role": "user", "content": "Explain what a computer is in one sentence."}]),
    ChatEvalPrompt(
        "eval_07",
        "multi_turn",
        [
            {"role": "user", "content": "My name is Alex."},
            {"role": "assistant", "content": "Nice to meet you, Alex!"},
            {"role": "user", "content": "What is my name?"},
        ],
    ),
)


def check_repetition(text: str, ngram: int = 3) -> bool:
    """Returns True if `text` exhibits repetitive n-gram looping (>= 3 repeats)."""
    words = text.lower().split()
    if len(words) < ngram * 3:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram + 1):
        key = tuple(words[i : i + ngram])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= 3:
            return True
    return False
