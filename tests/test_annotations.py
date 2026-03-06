"""Tests for annotations module."""

import pytest

from dspy_logits.annotations import (
    LogProbOf,
    TopLogProbOf,
    TokenAggregation,
    TokenGroupsFn,
    MatchFn,
)


class TestLogProbOf:
    def test_default_aggregation(self) -> None:
        ann = LogProbOf("field")
        assert ann.field == "field"
        assert ann.aggregation == "sum"

    def test_explicit_aggregation(self) -> None:
        ann = LogProbOf("x", aggregation="first_token")
        assert ann.field == "x"
        assert ann.aggregation == "first_token"

    def test_aggregation_values(self) -> None:
        for agg in ("sum", "first_token", "mean"):
            ann = LogProbOf("f", aggregation=agg)  # type: ignore[arg-type]
            assert ann.aggregation == agg


class TestTopLogProbOf:
    def test_minimal(self) -> None:
        ann = TopLogProbOf("field")
        assert ann.field == "field"
        assert ann.candidates is None
        assert ann.token_groups is None
        assert ann.match is None
        assert ann.normalize is False

    def test_full(self) -> None:
        def group(t: str) -> str | None:
            return "y" if t in ("yes", "true") else "n" if t in ("no", "false") else None

        def match(t: str, c: str) -> bool:
            return c in t

        ann = TopLogProbOf(
            "answer",
            candidates=["yes", "no"],
            token_groups=group,
            match=match,
            normalize=True,
        )
        assert ann.field == "answer"
        assert ann.candidates == ["yes", "no"]
        assert ann.token_groups is group
        assert ann.match is match
        assert ann.normalize is True

    def test_token_groups_callable(self) -> None:
        ann = TopLogProbOf("x", token_groups=lambda t: t.lower() if t else None)
        assert ann.token_groups is not None
        assert ann.token_groups("YES") == "yes"
