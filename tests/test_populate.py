"""Tests for population strategies."""

import math

import pytest
from pydantic import BaseModel

from dspy_logits._metadata import extract_logprob_metadata
from dspy_logits._populate import populate_logprob_fields
from tests.conftest import (
    SignatureWithLogProb,
    SignatureWithTopLogProb,
    SignatureWithTopLogProbAlias,
    SignatureNested,
    SignatureList,
    make_content_logprobs,
    make_content_logprobs_with_top,
)


class TestPopulateLogprobFieldsNoData:
    def test_none_logprobs_data_returns_unchanged(self) -> None:
        value = {"output": {"is_valid": True, "score": None}}
        out = populate_logprob_fields(
            SignatureWithLogProb,
            value,
            completion_text="",
            logprobs_data=None,
        )
        assert out is value
        assert value["output"]["score"] is None

    def test_empty_content_returns_unchanged(self) -> None:
        value = {"output": {"is_valid": True, "score": None}}
        out = populate_logprob_fields(
            SignatureWithLogProb,
            value,
            completion_text="",
            logprobs_data={"content": []},
        )
        assert out is value
        assert value["output"]["score"] is None


class TestPopulateLogprobFieldsLogProbOf:
    def test_single_bool_value(self) -> None:
        # Completion like: "output": "is_valid": true
        completion = '{"output": {"is_valid": true}}'
        # Tokens that include "true" with a logprob
        content = make_content_logprobs([
            ('{"output":', -0.1),
            ('{"is_valid":', -0.1),
            ('true', -0.05),
            ('}', -0.1),
        ])
        value = {"output": {"is_valid": True, "score": None}}
        out = populate_logprob_fields(
            SignatureWithLogProb,
            value,
            completion,
            {"content": content},
        )
        assert out is value
        assert "score" in value["output"]
        assert isinstance(value["output"]["score"], (int, float))
        # Score should be the logprob we attached to the token(s) for "true"
        assert value["output"]["score"] != float("-inf")

    def test_missing_source_sets_neg_inf(self) -> None:
        value = {"output": {"is_valid": None, "score": None}}
        content = make_content_logprobs([('{}', -0.1)])
        populate_logprob_fields(
            SignatureWithLogProb,
            value,
            "{}",
            {"content": content},
        )
        assert value["output"]["score"] == float("-inf")


class TestPopulateLogprobFieldsTopLogProbOf:
    def test_fills_scores_dict(self) -> None:
        completion = '{"sentiment": "positive"}'
        # One content token with top_logprobs for positive/negative/neutral
        content = make_content_logprobs_with_top([
            ('{"sentiment":', -0.1, []),
            ('"positive"', -0.2, [
                ("positive", -0.2),
                ("negative", -2.0),
                ("neutral", -1.5),
            ]),
        ])
        value = {"output": {"sentiment": "positive", "scores": None}}
        populate_logprob_fields(
            SignatureWithTopLogProb,
            value,
            completion,
            {"content": content},
        )
        assert isinstance(value["output"]["scores"], dict)
        assert "positive" in value["output"]["scores"]
        assert "negative" in value["output"]["scores"]
        assert "neutral" in value["output"]["scores"]
        assert value["output"]["scores"]["positive"] == pytest.approx(-0.2)

    def test_fills_scores_dict_with_type_alias(self) -> None:
        """TopLogProbOf with Literal alias (sentiment: SentimentClass, dict[SentimentClass, float])."""
        completion = '{"sentiment": "positive"}'
        content = make_content_logprobs_with_top([
            ('{"sentiment":', -0.1, []),
            ('"positive"', -0.2, [
                ("positive", -0.2),
                ("negative", -2.0),
                ("neutral", -1.5),
            ]),
        ])
        value = {"output": {"sentiment": "positive", "scores": None}}
        populate_logprob_fields(
            SignatureWithTopLogProbAlias,
            value,
            completion,
            {"content": content},
        )
        assert isinstance(value["output"]["scores"], dict)
        assert value["output"]["scores"]["positive"] == pytest.approx(-0.2)
        assert value["output"]["scores"]["negative"] == pytest.approx(-2.0)
        assert value["output"]["scores"]["neutral"] == pytest.approx(-1.5)


class TestPopulateLogprobFieldsNested:
    def test_nested_output_dict(self) -> None:
        completion = '{"output": {"flag": true}}'
        content = make_content_logprobs([
            ('{"output":', -0.1),
            ('{"flag":', -0.1),
            ('true', -0.03),
            ('}', -0.1),
        ])
        value = {"output": {"flag": True, "flag_score": None}}
        populate_logprob_fields(
            SignatureNested,
            value,
            completion,
            {"content": content},
        )
        assert isinstance(value["output"]["flag_score"], (int, float))


class TestPopulateLogprobFieldsList:
    def test_list_items_populated(self) -> None:
        completion = '{"predictions": [{"direction": "up"}, {"direction": "down"}]}'
        content = make_content_logprobs([
            ('{"predictions":', -0.1),
            ('[{"direction":', -0.1),
            ('"up"', -0.2),
            ('},', -0.1),
            ('{"direction":', -0.1),
            ('"down"', -0.5),
            ('}]}', -0.1),
        ])
        value = {
            "predictions": [
                {"direction": "up", "direction_score": None},
                {"direction": "down", "direction_score": None},
            ]
        }
        populate_logprob_fields(
            SignatureList,
            value,
            completion,
            {"content": content},
        )
        assert isinstance(value["predictions"][0]["direction_score"], (int, float))
        assert isinstance(value["predictions"][1]["direction_score"], (int, float))


class TestPopulateLogprobFieldsObjectStyleLogprobs:
    def test_content_from_object_with_content_attr(self) -> None:
        completion = '{"output": {"is_valid": true}}'
        # Tokens must match completion so character-offset lookup finds "true"
        content_list = make_content_logprobs([
            ('{"output": {"is_valid": ', -0.01),
            ("true", -0.1),
            ("}}", -0.01),
        ])
        value = {"output": {"is_valid": True, "score": None}}

        class ObjWithContent:
            content = content_list

        populate_logprob_fields(
            SignatureWithLogProb,
            value,
            completion,
            ObjWithContent(),
        )
        assert value["output"]["score"] != float("-inf")
