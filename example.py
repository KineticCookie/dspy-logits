"""Example usage of dspy-logits for extracting log probabilities.

This demonstrates:
1. LogProbOf - Extracting confidence scores for generated values
2. TopLogProbOf - Getting probability distributions over all candidates
3. Token grouping - Aggregating probabilities for token variants
4. Normalization - Converting to probability distributions
"""

import math
from typing import Annotated, Literal, Optional

import dspy
from pydantic import BaseModel

from dspy_logits import LogitJsonAdapter, LogProbOf, TopLogProbOf


# Example 1: Simple boolean classification with confidence score
class ValidationOutput(BaseModel):
    """Output for email validation with confidence score."""

    is_valid: bool
    # Confidence score - populated automatically by the adapter
    is_valid_logprob: Annotated[Optional[float], LogProbOf("is_valid")] = None


class ValidationSignature(dspy.Signature):
    """Determine if the input is a valid email address."""

    email: str = dspy.InputField()
    output: ValidationOutput = dspy.OutputField()


# Example 2: Multi-class classification with probability distribution
class GenreOutput(BaseModel):
    """Output for genre classification with scores for all options."""

    genre: Literal["fiction", "non-fiction", "poetry", "drama"]
    # Probability distribution over all genres
    genre_logprobs: Annotated[
        Optional[dict[Literal["fiction", "non-fiction", "poetry", "drama"], float]],
        TopLogProbOf("genre"),
    ] = None


class GenreClassification(dspy.Signature):
    """Classify the genre of the given text."""

    text: str = dspy.InputField()
    output: GenreOutput = dspy.OutputField()


# Example 3: Sentiment analysis with probability distribution
class SentimentOutput(BaseModel):
    """Output for sentiment analysis with scores for all sentiments."""

    sentiment: Literal["positive", "negative", "neutral"]
    # Probability distribution over all sentiments
    all_scores: Annotated[
        Optional[dict[Literal["positive", "negative", "neutral"], float]],
        TopLogProbOf("sentiment"),
    ] = None


class SentimentAnalysis(dspy.Signature):
    """Analyze the sentiment of the given text."""

    text: str = dspy.InputField()
    output: SentimentOutput = dspy.OutputField()


# Example 4: Binary classification with token grouping
def _classify_token(token: str) -> str:
    """Classify tokens into yes/no/other groups.

    Handles multiple ways the model might express affirmative/negative responses.
    """
    token_lower = token.lower()

    yes_variants = ["yes", "true", "y", "positive", "да"]
    no_variants = ["no", "false", "n", "negative", "нет"]

    if any(variant in token_lower for variant in yes_variants):
        return "yes"
    if any(variant in token_lower for variant in no_variants):
        return "no"
    return "other"


class BinaryOutput(BaseModel):
    """Output for yes/no questions with grouped token probabilities."""

    answer: Literal["yes", "no", "other"]
    # Normalized probability distribution with grouped token variants
    grouped_scores: Annotated[
        Optional[dict[Literal["yes", "no", "other"], float]],
        TopLogProbOf(
            "answer",
            token_groups=_classify_token,
            normalize=True,  # Normalize to probability distribution
        ),
    ] = None


class BinaryQuestion(dspy.Signature):
    """Answer a yes/no question."""

    question: str = dspy.InputField()
    output: BinaryOutput = dspy.OutputField()


def main() -> None:
    """Run examples demonstrating dspy-logits functionality."""

    dspy.configure(adapter=LogitJsonAdapter())

    class SpamDetection(BaseModel):
        is_spam: bool
        confidence: Annotated[Optional[float], LogProbOf("is_spam")] = None

    class Classify(dspy.Signature):
        """Determine if email is spam."""
        sentence: str = dspy.InputField()
        prediction: SpamDetection = dspy.OutputField()

    classify = dspy.Predict(Classify)

    print("INCREASE YOUR RAM WITH THIS ONE SIMPLE TRICK.")
    res = classify(sentence="INCREASE YOUR RAM WITH THIS ONE SIMPLE TRICK.")
    print(res.prediction, f"p={math.exp(res.prediction.confidence) if res.prediction.confidence is not None else 'N/A'}")
    print("УВЕЛИЧЬТЕ СВОЮ RAM С ЭТИМ ПРОСТЫМ ПРИЕМОМ.")
    res = classify(sentence="УВЕЛИЧЬТЕ СВОЮ RAM С ЭТИМ ПРОСТЫМ ПРИЕМОМ.")
    print(res.prediction, f"p={math.exp(res.prediction.confidence) if res.prediction.confidence is not None else 'N/A'}")

    print("=" * 60)
    print("DSPy Logits Examples")
    print("=" * 60)

    # Example 1: Email validation with log probabilities
    print("\n1. Email Validation with Log Probabilities")
    print("-" * 60)

    validator = dspy.Predict(ValidationSignature)

    email1 = "test@example.com"
    result1 = validator(email=email1)
    print(f"Email: {email1}")
    print(f"Is Valid: {result1.output.is_valid}")
    print(f"Log Probability: {result1.output.is_valid_logprob}")
    print(f"Probability: {math.exp(result1.output.is_valid_logprob)}")

    email2 = "not-an-email"
    result2 = validator(email=email2)
    print(f"\nEmail: {email2}")
    print(f"Is Valid: {result2.output.is_valid}")
    print(f"Log Probability: {result2.output.is_valid_logprob}")
    print(f"Probability: {math.exp(result2.output.is_valid_logprob)}")

    # Example 2: Genre classification with all scores
    print("\n\n2. Genre Classification with Score Distribution")
    print("-" * 60)

    classifier = dspy.Predict(GenreClassification)

    texts_genre = [
        (
            "Once upon a time, in a land far away, there lived a brave knight.",
            "Clear fiction",
        ),
        ("The mitochondria is the powerhouse of the cell.", "Clear non-fiction"),
        (
            "In the depths of winter, I finally learned that within me there lay an invincible summer.",
            "Ambiguous - could be poetry or philosophy",
        ),
    ]

    for text, description in texts_genre:
        result = classifier(text=text)

        print(f"Text: {text}")
        print(f"Description: {description}")
        print(f"Classified Genre: {result.output.genre}")
        if result.output.genre_logprobs:
            print("Scores for all genres:")
            for genre, score in result.output.genre_logprobs.items():
                prob = math.exp(score)
                if prob > 0.001:  # Only show non-zero probabilities
                    bar = "█" * int(prob * 50)
                    print(f"  {genre:15s}: {bar} {prob:.4f}")
        else:
            print("Genre log probabilities: Not available")
        print()

    # Example 3: Sentiment analysis
    print("\n\n3. Sentiment Analysis")
    print("-" * 60)

    sentiment_analyzer = dspy.Predict(SentimentAnalysis)

    texts = [
        ("I absolutely love this product! It's amazing!", "Clear positive"),
        ("This is terrible. Complete waste of money.", "Clear negative"),
        ("It's okay, nothing special but not bad either.", "Clear neutral"),
        ("The quality is acceptable.", "Ambiguous"),
    ]

    for text, description in texts:
        result = sentiment_analyzer(text=text)
        print(f"\nText: {text}")
        print(f"Description: {description}")
        print(f"Sentiment: {result.output.sentiment}")
        if result.output.all_scores:
            print("All sentiment scores:")
            for sentiment, score in result.output.all_scores.items():
                prob = math.exp(score)
                if prob > 0.001:  # Only show non-zero probabilities
                    bar = "█" * int(prob * 50)
                    print(f"  {sentiment:10s}: {bar} {prob:.4f}")
        else:
            print("Sentiment scores: Not available")

    # Example 4: Binary classification with token grouping
    print("\n\n4. Binary Classification with Token Grouping")
    print("-" * 60)
    print("Grouping variants: yes/true/positive → 'yes', no/false/negative → 'no'")

    binary_predictor = dspy.Predict(BinaryQuestion)

    questions = [
        ("Is Paris the capital of France?", "Clear yes"),
        ("Is the Earth flat?", "Clear no"),
        ("Will it rain tomorrow?", "Uncertain - depends on location/forecast"),
    ]

    for question, description in questions:
        result = binary_predictor(question=question)
        print(f"\nQuestion: {question}")
        print(f"Description: {description}")
        print(f"Answer: {result.output.answer}")
        if result.output.grouped_scores:
            print("Grouped & Normalized Scores:")
            for answer, score in result.output.grouped_scores.items():
                prob = math.exp(score)
                bar = "█" * int(prob * 50)
                print(f"  {answer:5s}: {bar} {prob:.4f} (log: {score:.4f})")
        else:
            print("Grouped scores: Not available")

    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
