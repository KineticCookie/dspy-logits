"""Chat adapter: fills LogProbOf/TopLogProbOf fields from LM logprobs."""

from typing import Any

import dspy
from pydantic import BaseModel

from dspy_logits._metadata import extract_logprob_metadata
from dspy_logits._populate import populate_logprob_fields


class LogitChatAdapter(dspy.ChatAdapter):
    """ChatAdapter that fills LogProbOf / TopLogProbOf fields from LM logprobs."""

    def __call__(
        self,
        lm: "dspy.clients.lm.LM",
        lm_kwargs: dict[str, Any],
        signature: type[dspy.Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        logprob_metadata, toplogprob_metadata = extract_logprob_metadata(signature)

        if logprob_metadata or toplogprob_metadata:
            lm_kwargs = {**lm_kwargs, "logprobs": True}

        processed_signature = self._call_preprocess(lm, lm_kwargs, signature, inputs)
        messages = self.format(processed_signature, demos, inputs)
        raw_outputs = lm(messages=messages, **lm_kwargs)
        results = self._call_postprocess(processed_signature, signature, raw_outputs, lm)

        if not (logprob_metadata or toplogprob_metadata):
            return results

        processed_results = []
        for i, result in enumerate(results):
            raw_output = raw_outputs[i] if i < len(raw_outputs) else {}
            if isinstance(raw_output, dict):
                completion_text = raw_output.get("text", "")
                logprobs_data = raw_output.get("logprobs")
            else:
                completion_text = str(raw_output)
                logprobs_data = None

            if logprobs_data:
                result = populate_logprob_fields(
                    signature, result, completion_text, logprobs_data
                )
            else:
                _set_placeholders(result, logprob_metadata)

            processed_results.append(result)

        return processed_results


def _set_placeholders(result: dict[str, Any], logprob_metadata: dict) -> None:
    print(
        "Warning: logprobs not available from LM. Setting all LogProbOf fields to -inf. "
        "Ensure your LM supports logprobs and that logprobs=True is set in LM config."
    )
    for composite_field_name in logprob_metadata:
        if "." in composite_field_name:
            parent_field, child_field = composite_field_name.split(".", 1)
            if parent_field in result:
                parent_obj = result[parent_field]
                if isinstance(parent_obj, BaseModel):
                    setattr(parent_obj, child_field, float("-inf"))
        else:
            result[composite_field_name] = float("-inf")
