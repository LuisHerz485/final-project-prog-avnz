"""Pruebas de la partición y las métricas."""

import numpy as np
import pandas as pd
import pytest

from review_sentiment.modeling import (
    choose_threshold,
    classification_metrics,
    split_reviews,
)


def test_split_never_shares_texts_and_keeps_class_balance() -> None:
    rng = np.random.default_rng(0)
    reviews = pd.DataFrame(
        {
            "model_text": [f"texto {i}" for i in rng.integers(0, 600, 1_000)],
            "is_positive": (rng.random(1_000) < 0.9).astype(int),
        }
    )
    train, test = split_reviews(reviews, test_size=0.2, seed=0)
    assert len(train) + len(test) == len(reviews)
    assert not set(train["model_text"]) & set(test["model_text"])
    assert test["is_positive"].mean() == pytest.approx(0.9, abs=0.04)


def test_threshold_separates_classes() -> None:
    y_true = np.array([0] * 20 + [1] * 80)
    scores = np.concatenate([np.linspace(0, 0.3, 20), np.linspace(0.6, 1, 80)])
    threshold = choose_threshold(y_true, scores)
    assert 0.3 < threshold <= 0.6 or np.array_equal(scores >= threshold, y_true == 1)


def test_metrics_treat_negative_as_minority_class() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    metrics = classification_metrics(y_true, y_pred, np.array([0.1, 0.6, 0.7, 0.9]))
    assert metrics["ROC_AUC"] == pytest.approx(1.0)
    assert metrics["precisión_negativa"] == pytest.approx(1.0)
    assert metrics["sensibilidad_negativa"] == pytest.approx(0.5)
