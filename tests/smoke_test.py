"""Smoke test: import package and core symbols (used after building wheel/sdist)."""
import dspy_logits

assert dspy_logits.LogProbOf is not None
assert dspy_logits.TopLogProbOf is not None
assert dspy_logits.LogitChatAdapter is not None
assert dspy_logits.LogitJsonAdapter is not None
