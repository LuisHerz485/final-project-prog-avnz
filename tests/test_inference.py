"""Pruebas de la inferencia estadística."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from review_sentiment.inference import (
    adjusted_residuals,
    cramers_v,
    stratified_permutation_test,
)


def test_cramers_v_is_one_for_perfect_association() -> None:
    table = np.array([[50, 0], [0, 50]])
    chi2 = float(stats.chi2_contingency(table, correction=False).statistic)
    assert cramers_v(chi2, 100, (2, 2)) == pytest.approx(1.0)


def test_residuals_match_chi_square_in_two_by_two_table() -> None:
    reviews = pd.DataFrame(
        {
            "length_group": ["corta"] * 50 + ["larga"] * 50,
            "polarity": ["a"] * 40 + ["b"] * 10 + ["a"] * 25 + ["b"] * 25,
        }
    )
    table = pd.crosstab(reviews["length_group"], reviews["polarity"]).to_numpy()
    chi2 = float(stats.chi2_contingency(table, correction=False).statistic)
    residuals = adjusted_residuals(reviews).to_numpy()
    np.testing.assert_allclose(residuals**2, chi2)


def test_permutation_matches_mean_difference_and_detects_effect() -> None:
    rng = np.random.default_rng(0)
    group = np.repeat([True, False], 100)
    values = rng.normal(size=200) + group
    result = stratified_permutation_test(values, group, np.full(200, "x"), 500, 0)
    expected = values[group].mean() - values[~group].mean()
    assert result.statistic == pytest.approx(expected)
    assert result.p_value == pytest.approx(1 / 501)


def test_stratification_removes_confounding() -> None:
    rng = np.random.default_rng(1)
    strata = np.repeat(["a", "b"], 1_000)
    group = rng.random(2_000) < np.where(strata == "a", 0.8, 0.2)
    values = rng.normal(size=2_000) + 3 * (strata == "a")
    simple = stratified_permutation_test(values, group, np.full(2_000, "x"), 300, 1)
    stratified = stratified_permutation_test(values, group, strata, 300, 1)
    assert simple.p_value < 0.01
    assert abs(stratified.statistic) < 0.15
