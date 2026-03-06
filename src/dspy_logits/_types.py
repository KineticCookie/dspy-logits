"""Internal types for metadata and LM response shapes."""

from typing import Any, Callable, TypedDict, Protocol, Union

from dspy_logits.annotations import TokenAggregation, TokenGroupsFn, MatchFn


class LogProbParams(TypedDict):
    source_field: str
    aggregation: TokenAggregation


class TopLogProbParams(TypedDict):
    source_field: str
    candidates: list[str] | None
    token_groups: TokenGroupsFn
    match: MatchFn
    normalize: bool


LogProbMeta = dict[str, LogProbParams]
TopLogProbMeta = dict[str, TopLogProbParams]
LogprobValue = float | dict[str, float]


class _TopLogprobItemDict(TypedDict, total=False):
    token: str
    logprob: float


class _TopLogprobItemObj(Protocol):
    token: str
    logprob: float


TopLogprobItem = Union[_TopLogprobItemDict, _TopLogprobItemObj]


class ContentTokenEntry(TypedDict, total=False):
    token: str
    logprob: float
    top_logprobs: list[TopLogprobItem]


ParsedValue = str | bool | int | float | None


class _LogprobsData(Protocol):
    def get(self, key: str, default: Any = None) -> Any: ...


class _LogprobsDataWithContent(Protocol):
    content: Any


LogprobsDataLike = Union[_LogprobsData, _LogprobsDataWithContent]


class FieldInfoLike(Protocol):
    annotation: Any
