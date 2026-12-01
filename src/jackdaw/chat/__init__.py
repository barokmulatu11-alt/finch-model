"""Conversation support for Finch 2.0: serialisation, loss masks, context management, packing."""

from jackdaw.chat.format import (
    CHAT_SPECIAL_TOKENS,
    DEFAULT_SYSTEM_PROMPT,
    ChatFormat,
    ChatFormatError,
    Message,
)

__all__ = ["CHAT_SPECIAL_TOKENS", "DEFAULT_SYSTEM_PROMPT", "ChatFormat", "ChatFormatError", "Message"]
