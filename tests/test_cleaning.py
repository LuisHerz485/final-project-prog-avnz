"""Pruebas de la limpieza de datos."""

import pandas as pd
import pytest

from review_sentiment.cleaning import (
    clean_reviews,
    drop_invalid_and_duplicates,
    iqr_upper_bound,
    winsorize_upper,
)
from review_sentiment.config import NEGATIVE, POSITIVE


def test_duplicates_ignore_case_but_keep_other_users(raw_reviews: pd.DataFrame) -> None:
    result = drop_invalid_and_duplicates(raw_reviews)
    assert result["username"].tolist() == ["ana", "luis", "eva"]


def test_clean_reviews_imputes_and_derives_features(raw_reviews: pd.DataFrame) -> None:
    result = clean_reviews(raw_reviews, negative_max_rating=3, winsor_quantile=0.99)
    assert result["product_name"].tolist() == ["Tablet", "Tablet", "Desconocido"]
    assert result["helpful_votes"].tolist() == [0.0, 5.0, 10.0]
    assert result["recommended"].tolist() == ["true", "desconocido", "false"]
    assert result["source"].tolist() == ["BestBuy", "Amazon", "Amazon"]
    assert result["polarity"].tolist() == [POSITIVE, POSITIVE, NEGATIVE]
    assert result["word_count"].tolist() == [2, 2, 5]


def test_outlier_helpers() -> None:
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    assert iqr_upper_bound(values) == pytest.approx(7.0)
    assert winsorize_upper(values, 0.75).max() == pytest.approx(4.0)
