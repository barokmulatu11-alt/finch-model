"""The conversation format: messages -> token ids, and which tokens the model is trained to produce.

Serialisation (each <|...|> is ONE token id, never spelled out as characters):

    <|system|>You are Finch...<|end|><|user|>Hi!<|end|><|assistant|>Hello!<|end|>

    turn      = <role token> content <|end|>
    roles     = system (optional, first only), then user / assistant strictly alternating,
                starting with user
    inference = the conversation so far + <|assistant|>; the model writes the reply and
                emits <|end|> when its turn is over (generation stops there)

Why special tokens rather than text like "User:"
    - A user cannot forge a turn: message *content* is encoded with allow_special=False,
      so typing "<|assistant|>" yields ordinary byte tokens, not the special id. Only this
      module inserts special ids.
    - One token per boundary is cheap and unambiguous for a small model.

Loss mask (training)
    The model is graded only on what the *assistant* says: every token of an assistant
    turn's content plus its closing <|end|>. User and system text, and role tokens,
    are context, not targets. A user's message cannot be predicted, and training on it
    would teach Finch to write the user's half of the conversation.
    For next-token training the mask applies to TARGETS: target position i (predicting
    ids[i + 1]) is trained iff output_mask[i + 1] is True.

Context management (inference)
    The model reads at most context_length tokens and needs room for its reply, so
    build_prompt keeps the system turn, then the most recent WHOLE turns that fit
    within max_prompt_tokens. If even the latest user message does not fit, its
    beginning is cut. Both facts are returned so callers can report them.
"""

from __future__ import annotations

from dataclasses import dataclass

CHAT_SPECIAL_TOKENS = ("<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<pad>")
ROLES = ("system", "user", "assistant")

# Wording drafted by Claude (Anthropic) on 2026-11-30 for Barok Labs to review; see
# data/chat_v1/templates/README.md. Kept short: every token of it costs context.
DEFAULT_SYSTEM_PROMPT = "You are Finch, a small AI assistant made by Barok Labs."


class ChatFormatError(ValueError):
    """A conversation that violates the format (unknown role, wrong order, empty content)."""


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class Prompt:
    ids: list[int]
    dropped_turns: int        # whole earlier turns left out to fit the context
    truncated_latest: bool    # the latest user message itself had to be cut


def as_messages(items) -> list[Message]:
    out = []
    for item in items:
        if isinstance(item, Message):
            out.append(item)
        elif isinstance(item, dict) and "role" in item and "content" in item:
            out.append(Message(str(item["role"]), item["content"]))
        else:
            raise ChatFormatError(f"not a message: {item!r}")
    return out


def validate(messages: list[Message], must_end_with: str) -> None:
    if not messages:
        raise ChatFormatError("conversation is empty")
    for i, m in enumerate(messages):
        if m.role not in ROLES:
            raise ChatFormatError(f"message {i}: unknown role {m.role!r}")
        if not isinstance(m.content, str) or not m.content.strip():
            raise ChatFormatError(f"message {i}: empty content")
        if m.role == "system" and i != 0:
            raise ChatFormatError(f"message {i}: system message must come first")
    turns = messages[1:] if messages[0].role == "system" else messages
    if not turns:
        raise ChatFormatError("conversation has no user message")
    for i, m in enumerate(turns):
        expected = "user" if i % 2 == 0 else "assistant"
        if m.role != expected:
            raise ChatFormatError(f"turn {i}: expected {expected}, got {m.role} (roles must alternate, user first)")
    if turns[-1].role != must_end_with:
        raise ChatFormatError(f"conversation must end with a {must_end_with} message")


class ChatFormat:
    def __init__(self, tokenizer):
        missing = [t for t in CHAT_SPECIAL_TOKENS if t not in getattr(tokenizer, "special_ids", {})]
        if missing:
            raise ChatFormatError(f"tokenizer lacks chat special tokens {missing}; it cannot be used for chat")
        self.tokenizer = tokenizer
        ids = tokenizer.special_ids
        self.eos_id, self.end_id, self.pad_id = ids["<eos>"], ids["<|end|>"], ids["<pad>"]
        self.role_ids = {"system": ids["<|system|>"], "user": ids["<|user|>"], "assistant": ids["<|assistant|>"]}

    # ---- encoding ---------------------------------------------------------------
    def encode_turn(self, message: Message) -> tuple[list[int], list[bool]]:
        """[role] content [end], with output_mask True on assistant content + end."""
        content = self.tokenizer.encode(message.content)  # allow_special=False: no forged turns
        ids = [self.role_ids[message.role]] + content + [self.end_id]
        is_output = message.role == "assistant"
        return ids, [False] + [is_output] * (len(content) + 1)

    def encode_conversation(self, messages, add_generation_prompt: bool = False) -> tuple[list[int], list[bool]]:
        """Training form (ends with an assistant turn) or, with add_generation_prompt, inference form."""
        messages = as_messages(messages)
        validate(messages, must_end_with="user" if add_generation_prompt else "assistant")
        ids: list[int] = []
        mask: list[bool] = []
        for m in messages:
            t_ids, t_mask = self.encode_turn(m)
            ids += t_ids
            mask += t_mask
        if add_generation_prompt:
            ids.append(self.role_ids["assistant"])
            mask.append(False)
        return ids, mask

    def build_prompt(self, messages, max_prompt_tokens: int) -> Prompt:
        """Inference prompt that fits in max_prompt_tokens, keeping the system turn and recent turns."""
        messages = as_messages(messages)
        validate(messages, must_end_with="user")
        system = messages[0] if messages[0].role == "system" else None
        turns = messages[1:] if system else messages
        head = self.encode_turn(system)[0] if system else []
        tail = [self.role_ids["assistant"]]
        encoded = [self.encode_turn(m)[0] for m in turns]

        budget = max_prompt_tokens - len(head) - len(tail)
        latest = encoded[-1]
        if budget < 3:
            raise ChatFormatError("max_prompt_tokens is too small for the system prompt")
        if len(latest) > budget:  # keep the role token, the END of the message, and <|end|>
            keep = budget - 2
            latest = [latest[0]] + latest[1:-1][-keep:] + [latest[-1]]
            return Prompt(head + latest + tail, dropped_turns=len(turns) - 1, truncated_latest=True)

        kept = [latest]
        used = len(latest)
        # walk back through earlier turns; stop at the first that does not fit, so the
        # kept history is always a contiguous, most-recent suffix that starts with a user turn
        i = len(encoded) - 2
        while i >= 1:
            pair = encoded[i - 1] + encoded[i]  # (user, assistant) pair, kept or dropped together
            if used + len(pair) > budget:
                break
            kept.insert(0, pair)
            used += len(pair)
            i -= 2
        kept_turns = 1 + 2 * (len(kept) - 1)  # latest user message + kept (user, assistant) pairs
        dropped = len(turns) - kept_turns
        return Prompt(head + [t for chunk in kept for t in chunk] + tail, dropped_turns=dropped, truncated_latest=False)

    # ---- decoding ---------------------------------------------------------------
    def decode_reply(self, ids: list[int]) -> str:
        """Text of a generated reply, up to (not including) <|end|> or <eos>."""
        out = []
        for i in ids:
            if i in (self.end_id, self.eos_id):
                break
            out.append(i)
        return self.tokenizer.decode(out, skip_special_tokens=True)
