# dspy-logits

DSPy adapters that fill annotated fields with log probabilities from LM responses.

Two annotations:

- **`LogProbOf`** – log probability of the value the model actually generated (e.g. confidence for a boolean).
- **`TopLogProbOf`** – log probabilities for a set of candidates (e.g. all labels in a classification), optionally with token grouping and normalization.

## Installation

```bash
pip install dspy-logits
```

From source:

```bash
git clone https://github.com/kineticcookie/dspy-logits.git
cd dspy-logits
pip install -e .
```

## Quick Start

### LogProbOf

Annotate a field with `LogProbOf("source_field")` to get the log probability of the generated value:

```python
from typing import Annotated, Optional
from pydantic import BaseModel
import dspy
from dspy_logits import LogProbOf, LogitJsonAdapter

class Output(BaseModel):
    is_valid: bool
    confidence: Annotated[Optional[float], LogProbOf("is_valid")] = None

class Validation(dspy.Signature):
    """Determine if input is valid."""
    input: str = dspy.InputField()
    output: Output = dspy.OutputField()

lm = dspy.LM("gpt-4o-mini", logprobs=True)
dspy.configure(lm=lm, adapter=LogitJsonAdapter())

result = dspy.Predict(Validation)(input="test@example.com")
print(result.output.confidence)  # e.g. -0.0001
```

### TopLogProbOf

Use for a distribution over candidates (e.g. Literal options). The annotated field gets a dict mapping each candidate to its log probability:

```python
from typing import Annotated, Literal, Optional

OutputClass = Literal["positive", "negative", "neutral"]

class Output(BaseModel):
    sentiment: OutputClass
    scores: Annotated[
        Optional[dict[OutputClass, float]],
        TopLogProbOf("sentiment")
    ] = None

result = predictor(text="I love this!")
print(result.output.scores)  # {"positive": -0.1, "negative": -5.2, "neutral": -3.8}
```

### Token grouping

Map multiple token forms to one label (e.g. "yes"/"true"/"y" → "yes"):

```python
TopLogProbOf(
    "answer",
    token_groups=lambda token: (
        "yes" if any(v in token.lower() for v in ["yes", "true", "y"])
        else "no" if any(v in token.lower() for v in ["no", "false", "n"])
        else None
    ),
    normalize=True
)
```

## API

### LogProbOf(field, aggregation="sum")

- `field` – name of the source field.
- `aggregation` – `"sum"` (default) or `"first_token"`.

### TopLogProbOf(field, candidates=None, token_groups=None, match=None, normalize=False)

- `field` – source field (typically a Literal).
- `candidates` – optional list of candidate strings; defaults to Literal values.
- `token_groups` – optional callable `(token: str) -> str | None` to group tokens.
- `match` – optional `(token, candidate) -> bool`.
- `normalize` – if True, softmax-normalize so probabilities sum to 1.

### Adapters

```python
from dspy_logits import LogitChatAdapter, LogitJsonAdapter

dspy.configure(lm=lm, adapter=LogitChatAdapter())   # chat
dspy.configure(lm=lm, adapter=LogitJsonAdapter())    # JSON (recommended)
```

## How it works

The adapter sees which output fields are annotated with `LogProbOf` or `TopLogProbOf`, turns those fields optional in the prompt so the LM doesn’t have to fill them, requests logprobs from the LM, locates the tokens for each source value, aggregates (sum/first-token or top_logprobs), and writes the results into the annotated fields.

## Tips

1. Annotated fields should be `Optional` so the LM can omit them.
2. Use `logprobs=True` (and for TopLogProbOf, `top_logprobs=5` or more).
3. When extraction fails you get `-inf`; use `math.exp(logprob)` to get probability, not `2 ** logprob`.

## Limitations

- Token–value matching is heuristic (string-based) and can fail on edge cases.
- Requires an LM that returns logprobs (and top_logprobs for TopLogProbOf).

## Example

Full runnable example:

```bash
python example.py
```

Covers LogProbOf, TopLogProbOf, token grouping, and normalization.

## Publishing (PyPI)

Releases are done from **git tags** on `master`: tag `vX.Y.Z` corresponds to version `X.Y.Z` on PyPI. Uses [uv](https://docs.astral.sh/uv/) for building and publishing ([uv guide](https://docs.astral.sh/uv/guides/publish/)).

### One-time setup

1. **Create the PyPI project** at [pypi.org](https://pypi.org) (if it doesn’t exist).
2. **Optional – trusted publishing from GitHub:**  
   In PyPI project → Publishing → Add a trusted publisher for this repo. Then you can publish from GitHub Actions without storing a token.

### Release steps (manual)

1. Set the version to match the release (and keep it in sync with the tag you’ll create):

   ```bash
   uv version 0.1.0   # or e.g. 0.2.0
   ```

2. Commit and tag (tag must start with `v`):

   ```bash
   git add pyproject.toml && git commit -m "Release 0.1.0" && git push
   git tag -a v0.1.0 -m "v0.1.0"
   git push --tags
   ```

3. Build (use `--no-sources` if you use `tool.uv.sources` so the package builds without custom sources):

   ```bash
   uv build --no-sources
   ```

4. Publish (use a PyPI token if not using trusted publishing):

   ```bash
   uv publish
   # or: UV_PUBLISH_TOKEN=pypi-xxx uv publish
   ```

5. Sanity-check install:

   ```bash
   uv run --with dspy-logits --no-project -- python -c "import dspy_logits; print(dspy_logits.__file__)"
   ```

### Release via GitHub Actions (tag-triggered)

If you set up **trusted publishing** on PyPI, you can use the workflow in `.github/workflows/publish.yml`: push a tag `v*` (e.g. `v0.1.0`) and the workflow will build and run `uv publish`. Ensure the version in `pyproject.toml` matches the tag (e.g. `0.1.0` for `v0.1.0`) before pushing the tag—e.g. run `uv version 0.1.0`, commit, then tag and push.
