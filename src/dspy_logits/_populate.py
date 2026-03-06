"""Population strategies: fill LogProbOf/TopLogProbOf fields from LM logprobs."""

from typing import Any, Literal, Annotated, Union, get_args, get_origin
from functools import reduce
import math

import dspy
from pydantic import BaseModel

from dspy_logits.annotations import TokenAggregation, TokenGroupsFn, MatchFn
from dspy_logits._types import (
    LogProbParams,
    TopLogProbParams,
    LogProbMeta,
    TopLogProbMeta,
    ContentTokenEntry,
    TopLogprobItem,
    LogprobValue,
    ParsedValue,
    LogprobsDataLike,
    FieldInfoLike,
)
from dspy_logits._metadata import extract_logprob_metadata


_NEG_INF = float("-inf")
_JSON_SYNTAX_TOKENS = {'"', ':', ',', '{', '}', '\\"', ' \\"', '\\":', ' ', ''}
_JSON_STRIP_CHARS = '"\'\'` \\'


def _clean_token_text(token: str) -> str:
    return token.strip().strip(_JSON_STRIP_CHARS)


def _get_content_logprobs(logprobs_data: LogprobsDataLike | None) -> list[ContentTokenEntry]:
    if not logprobs_data:
        return []
    if hasattr(logprobs_data, "content"):
        return logprobs_data.content or []
    return logprobs_data.get("content", []) or []


def _aggregate_logprobs(logprobs_data: list[ContentTokenEntry], aggregation: TokenAggregation) -> float:
    if not logprobs_data:
        return _NEG_INF
    if aggregation == "first_token":
        return logprobs_data[0].get("logprob", _NEG_INF)
    if aggregation == "sum":
        return float(sum(t.get("logprob", _NEG_INF) for t in logprobs_data))
    if aggregation == "mean":
        logprobs = [t.get("logprob", _NEG_INF) for t in logprobs_data]
        return float(sum(logprobs) / len(logprobs))
    return _NEG_INF


def _extract_token_sequence_for_value(
    content: str,
    value: ParsedValue,
    logprobs_content: list[ContentTokenEntry],
    field_name: str | None = None,
    start_token_idx: int = 0,
) -> tuple[list[ContentTokenEntry], int]:
    if isinstance(value, bool):
        value_str = "true" if value else "false"
    elif value is None:
        value_str = "null"
    elif isinstance(value, str):
        value_str = value
    else:
        value_str = str(value).strip()

    if field_name:
        found_field = False
        tokens_for_value = []
        for i, token_data in enumerate(logprobs_content[start_token_idx:], start=start_token_idx):
            token = token_data.get("token", "")
            if field_name in token or token.strip('"\\').strip() == field_name:
                found_field = True
                continue
            if found_field:
                token_stripped = token.strip()
                if token_stripped in [':', '",', '":', '\\":', ' ', '', '"', '\\"', ' \\"']:
                    continue
                if tokens_for_value and token_stripped in ['\\"', '"', '",', '",}', '"}', ',', '\\"', '\\,']:
                    break
                if value_str in token or token.strip().strip('"\\').strip() == value_str:
                    tokens_for_value.append(token_data)
                    if isinstance(value, (bool, type(None))):
                        break
                    continue
                elif tokens_for_value:
                    if token_stripped and token_stripped not in ['{', '}', '[', ']']:
                        tokens_for_value.append(token_data)
                        continue
                    break
                elif token_stripped and token_stripped not in ['{', '}', '[', ']', ',']:
                    tokens_for_value.append(token_data)
                    if isinstance(value, (bool, type(None))):
                        break
        if tokens_for_value:
            return tokens_for_value, i + 1

    start_idx = content.find(value_str)
    if start_idx == -1:
        return [], start_token_idx
    end_idx = start_idx + len(value_str)
    char_pos = 0
    tokens_for_value = []
    for token_data in logprobs_content:
        token = token_data.get("token", "")
        token_end = char_pos + len(token)
        if token_end > start_idx and char_pos < end_idx:
            tokens_for_value.append(token_data)
        char_pos = token_end
        if char_pos >= end_idx:
            break
    return tokens_for_value, start_token_idx + len(tokens_for_value)


def _set_field_value(obj: BaseModel | dict, field: str, value: LogprobValue) -> None:
    if isinstance(obj, BaseModel):
        setattr(obj, field, value)
    else:
        obj[field] = value


def _get_field_value(obj: BaseModel | dict, field: str) -> Any:
    if isinstance(obj, BaseModel):
        return getattr(obj, field, None)
    return obj.get(field) if isinstance(obj, dict) else None


def _first_value_token_index(tokens: list[ContentTokenEntry]) -> int:
    syntax = _JSON_SYNTAX_TOKENS | {'\\",'}
    for i, tok in enumerate(tokens):
        t = tok.get("token", "").strip()
        if t and t not in syntax and not t.isspace():
            return i
    return 0


def _scores_from_top_logprobs(
    top_logprobs: list[TopLogprobItem],
    candidate_list: list[str],
    token_groups: TokenGroupsFn,
    match: MatchFn,
) -> dict[str, float]:
    def item_token_logprob(item: TopLogprobItem) -> tuple[str, float]:
        if hasattr(item, "token"):
            return _clean_token_text(item.token), getattr(item, "logprob", _NEG_INF)
        return _clean_token_text(item.get("token", "")), item.get("logprob", _NEG_INF)

    if token_groups:
        group_logprobs: dict[str, list[float]] = {}
        for item in top_logprobs:
            token_text, logprob = item_token_logprob(item)
            group_name = token_groups(token_text)
            if group_name:
                group_logprobs.setdefault(group_name, []).append(logprob)
        return {
            g: float(reduce(math.logaddexp, l)) if l else _NEG_INF
            for g, l in group_logprobs.items()
        }

    scores_dict: dict[str, float] = {}
    for candidate in candidate_list:
        found = False
        for item in top_logprobs:
            token_text, logprob = item_token_logprob(item)
            token_clean = token_text.strip().strip('"\'` \\')
            if match:
                if match(token_clean, candidate):
                    scores_dict[candidate] = logprob
                    found = True
                    break
            elif candidate in token_text or token_clean == candidate:
                scores_dict[candidate] = logprob
                found = True
                break
        if not found:
            scores_dict[candidate] = _NEG_INF
    return scores_dict


def _normalize_scores(scores_dict: dict[str, float]) -> dict[str, float]:
    if not scores_dict:
        return scores_dict
    log_sum_exp = float(reduce(math.logaddexp, scores_dict.values()))
    for k in scores_dict:
        scores_dict[k] = float(scores_dict[k] - log_sum_exp)
    return scores_dict


def _get_source_annotation(
    signature: type[dspy.Signature],
    composite_field_name: str,
    source_field: str,
) -> Any:
    if "." in composite_field_name:
        parent_name, _ = composite_field_name.split(".", 1)
        parent_info = signature.output_fields.get(parent_name)
        if parent_info and isinstance(parent_info.annotation, type) and issubclass(parent_info.annotation, BaseModel):
            f = parent_info.annotation.model_fields.get(source_field)
            return f.annotation if f else None
        return None
    info = signature.output_fields.get(source_field)
    return info.annotation if info else None


def _get_target_base_type(field_info: FieldInfoLike | None) -> type:
    if not field_info:
        return float
    ann = field_info.annotation
    if get_origin(ann) is Annotated:
        ann = get_args(ann)[0]
    if get_origin(ann) is Union:
        ann = next((a for a in get_args(ann) if a is not type(None)), ann)
    return ann


def _populate_logprob_of_list(
    list_field: str,
    target_field: str,
    params: LogProbParams,
    value: dict[str, Any],
    completion_text: str,
    content_logprobs: list[ContentTokenEntry],
) -> None:
    list_obj = value.get(list_field)
    if not list_obj or not isinstance(list_obj, list):
        return
    source_field = params["source_field"]
    aggregation = params["aggregation"]
    offset = 0
    for item in list_obj:
        if item is None:
            continue
        src = _get_field_value(item, source_field)
        if src is None:
            _set_field_value(item, target_field, _NEG_INF)
            continue
        tokens, end_offset = _extract_token_sequence_for_value(
            completion_text, src, content_logprobs, source_field, offset
        )
        _set_field_value(item, target_field, _aggregate_logprobs(tokens, aggregation))
        offset = end_offset


def _populate_logprob_of_single(
    signature: type[dspy.Signature],
    composite_field_name: str,
    params: LogProbParams,
    value: dict[str, Any],
    completion_text: str,
    content_logprobs: list[ContentTokenEntry],
) -> None:
    source_field = params["source_field"]
    aggregation = params["aggregation"]
    if "." in composite_field_name:
        parent_field, target_field = composite_field_name.split(".", 1)
        parent_obj = value.get(parent_field)
        if parent_obj is None:
            return
        if isinstance(parent_obj, BaseModel):
            source_value = getattr(parent_obj, source_field, None)
            target_field_info = parent_obj.__class__.model_fields.get(target_field)
        else:
            source_value = parent_obj.get(source_field) if isinstance(parent_obj, dict) else None
            target_field_info = None
    else:
        target_field = composite_field_name
        source_value = value.get(source_field)
        target_field_info = signature.output_fields.get(target_field)
        parent_obj = value

    if source_value is None:
        _set_field_value(parent_obj, target_field, _NEG_INF)
        return

    base_type = _get_target_base_type(target_field_info)
    if get_origin(base_type) is dict:
        source_annotation = _get_source_annotation(signature, composite_field_name, source_field)
        if source_annotation and get_origin(source_annotation) is Literal:
            literal_values = get_args(source_annotation)
            scores = {}
            for lit in literal_values:
                tokens, _ = _extract_token_sequence_for_value(
                    completion_text, lit, content_logprobs, source_field
                )
                scores[lit] = _aggregate_logprobs(tokens, aggregation)
            _set_field_value(parent_obj, target_field, scores)
        else:
            _set_field_value(parent_obj, target_field, {})
        return

    tokens, _ = _extract_token_sequence_for_value(
        completion_text, source_value, content_logprobs, source_field
    )
    _set_field_value(parent_obj, target_field, _aggregate_logprobs(tokens, aggregation))


def _get_toplogprob_candidate_list(
    signature: type[dspy.Signature],
    composite_field_name: str,
    source_field: str,
    candidates: list[str] | None,
    list_field: str | None = None,
) -> list[str] | None:
    if list_field:
        list_field_info = signature.output_fields.get(list_field)
        if not list_field_info or get_origin(list_field_info.annotation) is not list:
            return candidates
        item_type = get_args(list_field_info.annotation)[0] if get_args(list_field_info.annotation) else None
        if not (item_type and isinstance(item_type, type) and issubclass(item_type, BaseModel)):
            return candidates
        source_field_info = item_type.model_fields.get(source_field)
        source_annotation = source_field_info.annotation if source_field_info else None
    else:
        source_annotation = _get_source_annotation(signature, composite_field_name, source_field)

    if source_annotation and get_origin(source_annotation) is Literal:
        return candidates if candidates else list(get_args(source_annotation))
    return candidates


def _populate_toplogprob_of_list(
    signature: type[dspy.Signature],
    list_field: str,
    target_field: str,
    params: TopLogProbParams,
    value: dict[str, Any],
    completion_text: str,
    content_logprobs: list[ContentTokenEntry],
) -> None:
    source_field = params["source_field"]
    candidates = params["candidates"]
    token_groups = params["token_groups"]
    match = params["match"]
    normalize = params["normalize"]
    candidate_list = _get_toplogprob_candidate_list(
        signature, f"{list_field}[*].{target_field}", source_field, candidates, list_field
    )
    if not candidate_list:
        return
    list_obj = value.get(list_field)
    if not list_obj or not isinstance(list_obj, list):
        return
    offset = 0
    for item in list_obj:
        if item is None:
            continue
        src = _get_field_value(item, source_field)
        if src is None:
            _set_field_value(item, target_field, {})
            continue
        tokens, end_offset = _extract_token_sequence_for_value(
            completion_text, src, content_logprobs, source_field, offset
        )
        if not tokens:
            _set_field_value(item, target_field, {})
            continue
        idx = _first_value_token_index(tokens)
        top_logprobs = tokens[idx].get("top_logprobs", [])
        scores = _scores_from_top_logprobs(top_logprobs, candidate_list, token_groups, match)
        if normalize and scores:
            _normalize_scores(scores)
        _set_field_value(item, target_field, scores)
        offset = end_offset


def _populate_toplogprob_of_single(
    signature: type[dspy.Signature],
    composite_field_name: str,
    params: TopLogProbParams,
    value: dict[str, Any],
    completion_text: str,
    content_logprobs: list[ContentTokenEntry],
) -> None:
    source_field = params["source_field"]
    candidates = params["candidates"]
    token_groups = params["token_groups"]
    match = params["match"]
    normalize = params["normalize"]
    if "." in composite_field_name:
        parent_field, target_field = composite_field_name.split(".", 1)
        parent_obj = value.get(parent_field)
        if parent_obj is None:
            return
        source_value = _get_field_value(parent_obj, source_field)
    else:
        target_field = composite_field_name
        source_value = value.get(source_field)
        parent_obj = value

    if source_value is None:
        _set_field_value(parent_obj, target_field, {})
        return

    candidate_list = _get_toplogprob_candidate_list(
        signature, composite_field_name, source_field, candidates, list_field=None
    )
    if not candidate_list:
        _set_field_value(parent_obj, target_field, {})
        return

    tokens, _ = _extract_token_sequence_for_value(
        completion_text, source_value, content_logprobs, source_field
    )
    if not tokens:
        _set_field_value(parent_obj, target_field, {})
        return
    idx = _first_value_token_index(tokens)
    top_logprobs = tokens[idx].get("top_logprobs", [])
    scores = _scores_from_top_logprobs(top_logprobs, candidate_list, token_groups, match)
    if normalize and scores:
        _normalize_scores(scores)
    _set_field_value(parent_obj, target_field, scores)


def populate_logprob_fields(
    signature: type[dspy.Signature],
    value: dict[str, Any],
    completion_text: str,
    logprobs_data: LogprobsDataLike | None,
) -> dict[str, Any]:
    """Fill all LogProbOf and TopLogProbOf fields in value using logprobs_data."""
    if not logprobs_data:
        return value

    logprob_metadata, toplogprob_metadata = extract_logprob_metadata(signature)
    if not logprob_metadata and not toplogprob_metadata:
        return value

    content_logprobs = _get_content_logprobs(logprobs_data)
    if not content_logprobs:
        return value

    for composite_field_name, params in logprob_metadata.items():
        if "[*]." in composite_field_name:
            list_field, target_field = composite_field_name.split("[*].", 1)
            _populate_logprob_of_list(
                list_field, target_field, params,
                value, completion_text, content_logprobs,
            )
        else:
            _populate_logprob_of_single(
                signature, composite_field_name, params,
                value, completion_text, content_logprobs,
            )

    for composite_field_name, params in toplogprob_metadata.items():
        if "[*]." in composite_field_name:
            list_field, target_field = composite_field_name.split("[*].", 1)
            _populate_toplogprob_of_list(
                signature, list_field, target_field, params,
                value, completion_text, content_logprobs,
            )
        else:
            _populate_toplogprob_of_single(
                signature, composite_field_name, params,
                value, completion_text, content_logprobs,
            )

    return value
