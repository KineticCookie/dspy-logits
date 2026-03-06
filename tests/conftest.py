"""Shared fixtures for dspy-logits tests."""

from typing import Annotated, Literal, Optional

import dspy
import pytest
from pydantic import BaseModel

from dspy_logits.annotations import LogProbOf, TopLogProbOf


# --- Signatures (no logprob annotations) ---


class PlainOutput(BaseModel):
    answer: str


class PlainSignature(dspy.Signature):
    """Answer the question."""
    question: str = dspy.InputField()
    output: PlainOutput = dspy.OutputField()


# --- Signatures with LogProbOf ---


class OutputWithLogProb(BaseModel):
    is_valid: bool
    score: Annotated[Optional[float], LogProbOf("is_valid")] = None


class SignatureWithLogProb(dspy.Signature):
    """Validate the input."""
    input: str = dspy.InputField()
    output: OutputWithLogProb = dspy.OutputField()


class OutputWithLogProbFirstToken(BaseModel):
    label: str
    conf: Annotated[Optional[float], LogProbOf("label", aggregation="first_token")] = None


class SignatureLogProbFirstToken(dspy.Signature):
    output: OutputWithLogProbFirstToken = dspy.OutputField()


# --- Signatures with TopLogProbOf ---


# Alias case (as in README): dict keys and source field use a Literal alias
SentimentClass = Literal["positive", "negative", "neutral"]


class OutputWithTopLogProb(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    scores: Annotated[
        Optional[dict[str, float]],
        TopLogProbOf("sentiment"),
    ] = None


class OutputWithTopLogProbAlias(BaseModel):
    """Uses type alias for Literal (README-style)."""
    sentiment: SentimentClass
    scores: Annotated[
        Optional[dict[SentimentClass, float]],
        TopLogProbOf("sentiment"),
    ] = None


class SignatureWithTopLogProb(dspy.Signature):
    """Classify sentiment."""
    text: str = dspy.InputField()
    output: OutputWithTopLogProb = dspy.OutputField()


class SignatureWithTopLogProbAlias(dspy.Signature):
    """Classify sentiment (alias-based output type)."""
    text: str = dspy.InputField()
    output: OutputWithTopLogProbAlias = dspy.OutputField()


# --- Nested output (output.field.subfield) ---


class NestedWithLogProb(BaseModel):
    flag: bool
    flag_score: Annotated[Optional[float], LogProbOf("flag")] = None


class SignatureNested(dspy.Signature):
    output: NestedWithLogProb = dspy.OutputField()


# --- List of items with LogProbOf ---


class ItemWithScore(BaseModel):
    direction: Literal["up", "down"]
    direction_score: Annotated[Optional[float], LogProbOf("direction")] = None


class SignatureList(dspy.Signature):
    predictions: list[ItemWithScore] = dspy.OutputField()


# --- Mixed (LogProbOf + TopLogProbOf) ---


class OutputMixed(BaseModel):
    choice: Literal["a", "b"]
    choice_logprob: Annotated[Optional[float], LogProbOf("choice")] = None
    choice_scores: Annotated[Optional[dict[str, float]], TopLogProbOf("choice")] = None


class SignatureMixed(dspy.Signature):
    output: OutputMixed = dspy.OutputField()


# --- Fixtures ---


@pytest.fixture
def plain_signature() -> type[dspy.Signature]:
    return PlainSignature


@pytest.fixture
def signature_with_logprob() -> type[dspy.Signature]:
    return SignatureWithLogProb


@pytest.fixture
def signature_with_toplogprob() -> type[dspy.Signature]:
    return SignatureWithTopLogProb


@pytest.fixture
def signature_with_toplogprob_alias() -> type[dspy.Signature]:
    return SignatureWithTopLogProbAlias


@pytest.fixture
def signature_nested() -> type[dspy.Signature]:
    return SignatureNested


@pytest.fixture
def signature_list() -> type[dspy.Signature]:
    return SignatureList


@pytest.fixture
def signature_mixed() -> type[dspy.Signature]:
    return SignatureMixed


def make_content_logprobs(tokens: list[tuple[str, float]]) -> list[dict]:
    """Build content logprobs list from (token_text, logprob) pairs."""
    return [{"token": t, "logprob": lp} for t, lp in tokens]


def make_content_logprobs_with_top(
    tokens: list[tuple[str, float] | tuple[str, float, list[tuple[str, float]]]]
) -> list[dict]:
    """Build content logprobs with optional top_logprobs on each token."""
    out = []
    for item in tokens:
        if len(item) == 2:
            t, lp = item
            top = []
        else:
            t, lp, top = item
            top = [{"token": tt, "logprob": ll} for tt, ll in top]
        out.append({"token": t, "logprob": lp, "top_logprobs": top})
    return out
