"""DSPy adapters that fill log-probability fields from LM responses."""

from dspy_logits.adapters.chat import LogitChatAdapter
from dspy_logits.adapters.json import LogitJsonAdapter

__all__ = ["LogitChatAdapter", "LogitJsonAdapter"]
