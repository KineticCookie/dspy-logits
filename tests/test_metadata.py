"""Tests for metadata extraction."""

import pytest

import dspy

from dspy_logits._metadata import extract_logprob_metadata
from tests.conftest import (
    PlainSignature,
    SignatureWithLogProb,
    SignatureWithTopLogProb,
    SignatureWithTopLogProbAlias,
    SignatureNested,
    SignatureList,
    SignatureMixed,
)


class TestExtractLogprobMetadataPlain:
    def test_no_annotations_returns_empty(self) -> None:
        log_meta, top_meta = extract_logprob_metadata(PlainSignature)
        assert log_meta == {}
        assert top_meta == {}


class TestExtractLogprobMetadataLogProbOf:
    def test_single_nested_logprob(self) -> None:
        log_meta, top_meta = extract_logprob_metadata(SignatureWithLogProb)
        assert top_meta == {}
        assert "output.score" in log_meta
        assert log_meta["output.score"]["source_field"] == "is_valid"
        assert log_meta["output.score"]["aggregation"] == "sum"

    def test_first_token_aggregation(self) -> None:
        from tests.conftest import SignatureLogProbFirstToken

        log_meta, _ = extract_logprob_metadata(SignatureLogProbFirstToken)
        assert "output.conf" in log_meta
        assert log_meta["output.conf"]["aggregation"] == "first_token"


class TestExtractLogprobMetadataTopLogProbOf:
    def test_single_toplogprob(self) -> None:
        log_meta, top_meta = extract_logprob_metadata(SignatureWithTopLogProb)
        assert log_meta == {}
        assert "output.scores" in top_meta
        params = top_meta["output.scores"]
        assert params["source_field"] == "sentiment"
        assert params["candidates"] is None
        assert params["token_groups"] is None
        assert params["match"] is None
        assert params["normalize"] is False

    def test_single_toplogprob_with_type_alias(self) -> None:
        """Source field and dict key use Literal alias (README-style)."""
        log_meta, top_meta = extract_logprob_metadata(SignatureWithTopLogProbAlias)
        assert log_meta == {}
        assert "output.scores" in top_meta
        params = top_meta["output.scores"]
        assert params["source_field"] == "sentiment"
        assert params["candidates"] is None


class TestExtractLogprobMetadataNested:
    def test_nested_output(self) -> None:
        log_meta, _ = extract_logprob_metadata(SignatureNested)
        assert "output.flag_score" in log_meta
        assert log_meta["output.flag_score"]["source_field"] == "flag"


class TestExtractLogprobMetadataList:
    def test_list_of_models(self) -> None:
        log_meta, _ = extract_logprob_metadata(SignatureList)
        assert "predictions[*].direction_score" in log_meta
        assert log_meta["predictions[*].direction_score"]["source_field"] == "direction"


class TestExtractLogprobMetadataMixed:
    def test_both_logprob_and_toplogprob(self) -> None:
        log_meta, top_meta = extract_logprob_metadata(SignatureMixed)
        assert "output.choice_logprob" in log_meta
        assert log_meta["output.choice_logprob"]["source_field"] == "choice"
        assert "output.choice_scores" in top_meta
        assert top_meta["output.choice_scores"]["source_field"] == "choice"
