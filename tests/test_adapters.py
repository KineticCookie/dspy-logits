"""Tests for adapters (with mocked LM)."""

from unittest.mock import MagicMock

import pytest

import dspy
from pydantic import BaseModel

from dspy_logits.adapters import LogitChatAdapter, LogitJsonAdapter
from dspy_logits._populate import populate_logprob_fields
from tests.conftest import (
    PlainSignature,
    SignatureWithLogProb,
    make_content_logprobs,
)


class TestLogitChatAdapter:
    def test_no_logprob_fields_passthrough(self) -> None:
        adapter = LogitChatAdapter()
        lm = MagicMock()
        lm.return_value = [{"text": "Output: output\n{\"answer\": \"yes\"}"}]
        lm_kwargs = {}
        signature = PlainSignature
        demos: list[dict] = []
        inputs = {"question": "Is it?"}
        # Avoid depending on DSPy ChatAdapter parse format: mock postprocess to return parsed result
        parsed = [{"output": {"answer": "yes"}}]
        adapter._call_preprocess = MagicMock(return_value=signature)
        adapter.format = MagicMock(return_value=[])
        adapter._call_postprocess = MagicMock(return_value=parsed)

        results = adapter(lm, lm_kwargs, signature, demos, inputs)

        assert results == parsed
        lm.assert_called_once()

    def test_with_logprob_fields_adds_logprobs_kwarg(self) -> None:
        adapter = LogitChatAdapter()
        lm = MagicMock()
        lm.return_value = [{"text": "Output: output\n{\"is_valid\": true}"}]
        lm_kwargs = {}
        adapter._call_preprocess = MagicMock(return_value=SignatureWithLogProb)
        adapter.format = MagicMock(return_value=[])
        adapter._call_postprocess = MagicMock(return_value=[{"output": {"is_valid": True, "score": None}}])

        adapter(lm, lm_kwargs, SignatureWithLogProb, [], {"input": "test"})

        lm.assert_called_once()
        assert lm.call_args[1].get("logprobs") is True

    def test_with_logprob_fields_calls_lm_with_messages(self) -> None:
        adapter = LogitChatAdapter()
        lm = MagicMock()
        lm.return_value = [
            {
                "text": '{"output": {"is_valid": true}}',
                "logprobs": {"content": make_content_logprobs([("true", -0.01)])},
            }
        ]
        # Mock parent to return parsed result that we can populate
        parsed = {"output": {"is_valid": True, "score": None}}
        adapter._call_preprocess = MagicMock(return_value=SignatureWithLogProb)
        adapter.format = MagicMock(return_value=[])
        adapter._call_postprocess = MagicMock(return_value=[parsed])

        results = adapter(lm, {"logprobs": False}, SignatureWithLogProb, [], {"input": "x"})

        assert len(results) == 1
        assert results[0]["output"]["score"] is not None
        assert isinstance(results[0]["output"]["score"], (int, float))


class TestLogitJsonAdapter:
    def test_no_logprob_fields_passthrough(self) -> None:
        adapter = LogitJsonAdapter()
        lm = MagicMock()
        lm.return_value = [{"text": '{"output": {"answer": "yes"}}'}]
        lm_kwargs = {}
        results = adapter(lm, lm_kwargs, PlainSignature, [], {"question": "?"})
        assert len(results) == 1
        assert lm_kwargs.get("logprobs") is not True

    def test_with_logprob_fields_sets_logprobs_true(self) -> None:
        adapter = LogitJsonAdapter()
        lm = MagicMock()
        lm.return_value = [{"text": "{}", "logprobs": {"content": []}}]
        adapter._call_preprocess = MagicMock(return_value=SignatureWithLogProb)
        adapter.format = MagicMock(return_value=[])
        adapter._call_postprocess = MagicMock(return_value=[{"output": {"is_valid": True, "score": None}}])

        adapter(lm, {}, SignatureWithLogProb, [], {"input": "x"})

        assert lm.call_args[1].get("logprobs") is True
