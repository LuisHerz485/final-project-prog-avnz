"""Pruebas del procesamiento de texto."""

import pandas as pd
import pytest

from review_sentiment.text import add_model_text, preprocess


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I can't recommend it", "not recommend"),
        ("It doesn\u2019t work!", "does not work"),
        ("Visit https://example.com/a?b=1 &amp; enjoy", "visit enjoy"),
        ("Five stars! Lovely", "lovely"),
        ("4.5 out of 5 stars, lovely", "lovely"),
        ("I give it 5-star quality", "quality"),
        ("12345 !!!", ""),
    ],
)
def test_preprocess(text: str, expected: str) -> None:
    assert preprocess(text) == expected


def test_add_model_text_drops_empty_reviews() -> None:
    reviews = pd.DataFrame({"review_text": ["5 stars", "great tablet"]})
    assert add_model_text(reviews)["model_text"].tolist() == ["great tablet"]
