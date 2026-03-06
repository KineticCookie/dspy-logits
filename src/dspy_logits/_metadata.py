"""Extract LogProbOf / TopLogProbOf metadata from a DSPy signature."""

from typing import Annotated, get_args, get_origin

import dspy
from pydantic import BaseModel

from dspy_logits.annotations import LogProbOf, TopLogProbOf
from dspy_logits._types import (
    LogProbMeta,
    TopLogProbMeta,
    LogProbParams,
    TopLogProbParams,
)


def extract_logprob_metadata(signature: type[dspy.Signature]) -> tuple[LogProbMeta, TopLogProbMeta]:
    """Scan signature output fields for LogProbOf/TopLogProbOf; return structured metadata."""
    logprob_metadata: LogProbMeta = {}
    toplogprob_metadata: TopLogProbMeta = {}

    for field_name, field_info in signature.output_fields.items():
        annotation = field_info.annotation

        if get_origin(annotation) is Annotated:
            args = get_args(annotation)
            for arg in args[1:]:
                if isinstance(arg, LogProbOf):
                    logprob_metadata[field_name] = {"source_field": arg.field, "aggregation": arg.aggregation}
                    break
                elif isinstance(arg, TopLogProbOf):
                    toplogprob_metadata[field_name] = {
                        "source_field": arg.field,
                        "candidates": arg.candidates,
                        "token_groups": arg.token_groups,
                        "match": arg.match,
                        "normalize": arg.normalize,
                    }
                    break

        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            for model_field_name, model_field_info in annotation.model_fields.items():
                for meta_item in model_field_info.metadata:
                    if isinstance(meta_item, LogProbOf):
                        logprob_metadata[f"{field_name}.{model_field_name}"] = {
                            "source_field": meta_item.field,
                            "aggregation": meta_item.aggregation,
                        }
                        break
                    elif isinstance(meta_item, TopLogProbOf):
                        toplogprob_metadata[f"{field_name}.{model_field_name}"] = {
                            "source_field": meta_item.field,
                            "candidates": meta_item.candidates,
                            "token_groups": meta_item.token_groups,
                            "match": meta_item.match,
                            "normalize": meta_item.normalize,
                        }
                        break

        elif get_origin(annotation) is list:
            list_item_type = get_args(annotation)[0] if get_args(annotation) else None
            if list_item_type and isinstance(list_item_type, type) and issubclass(list_item_type, BaseModel):
                for model_field_name, model_field_info in list_item_type.model_fields.items():
                    for meta_item in model_field_info.metadata:
                        if isinstance(meta_item, LogProbOf):
                            logprob_metadata[f"{field_name}[*].{model_field_name}"] = {
                                "source_field": meta_item.field,
                                "aggregation": meta_item.aggregation,
                            }
                            break
                        elif isinstance(meta_item, TopLogProbOf):
                            toplogprob_metadata[f"{field_name}[*].{model_field_name}"] = {
                                "source_field": meta_item.field,
                                "candidates": meta_item.candidates,
                                "token_groups": meta_item.token_groups,
                                "match": meta_item.match,
                                "normalize": meta_item.normalize,
                            }
                            break

    return logprob_metadata, toplogprob_metadata
