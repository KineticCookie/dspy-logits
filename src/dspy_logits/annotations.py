"""Annotations for declaring log-probability extraction on signature fields."""

from typing import Literal, Callable

TokenAggregation = Literal["sum", "first_token", "mean"]
TokenGroupsFn = Callable[[str], str | None] | None
MatchFn = Callable[[str, str], bool] | None


class LogProbOf:
    """
    Annotate a field to be filled with the log probability of another field's value.

    Use for confidence of the generated value (e.g. binary classification).
    The adapter fills the annotated field from LM logprobs after generation.

    Args:
        field: Source field name.
        aggregation: Token aggregation method.
            - "sum": Sum of logprobs for all tokens.
            - "first_token": Logprob of the first token.
            - "mean": Mean of logprobs for all tokens.
    """

    def __init__(self, field: str, aggregation: TokenAggregation = "sum") -> None:
        self.field = field
        self.aggregation = aggregation


class TopLogProbOf:
    """
    Annotate a field to be filled with log probabilities for all candidates (from top_logprobs).

    Use for distributions over options (e.g. multi-class). The adapter fills a dict
    mapping each candidate to its logprob at the token where the source field was generated.

    Args:
        field: Source field (typically Literal).
        candidates: Override candidate list; default is Literal values.
        token_groups: Map token text to group name (e.g. "yes"/"true" -> "yes").
        match: Custom (token, candidate) -> bool.
        normalize: If True, softmax so probabilities sum to 1.
    """

    def __init__(
        self,
        field: str,
        candidates: list[str] | None = None,
        token_groups: TokenGroupsFn = None,
        match: MatchFn = None,
        normalize: bool = False,
    ) -> None:
        self.field = field
        self.candidates = candidates
        self.token_groups = token_groups
        self.match = match
        self.normalize = normalize
