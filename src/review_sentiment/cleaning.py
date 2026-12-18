"""Limpieza: duplicados, imputación, variables derivadas y outliers."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from review_sentiment.config import NEGATIVE, POSITIVE

DUPLICATE_KEY: Final[tuple[str, ...]] = ("review_text", "review_title", "username")


def normalize_key(values: pd.Series[str]) -> pd.Series[str]:
    """Normaliza mayúsculas y espacios para comparar textos."""
    return (
        values.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    )


def drop_invalid_and_duplicates(reviews: pd.DataFrame) -> pd.DataFrame:
    """Elimina reseñas sin texto o sin calificación y las repetidas.

    La calificación es la variable objetivo, por lo que nunca se imputa. Dos filas
    son la misma reseña si coinciden texto, título y usuario; así se conservan
    opiniones cortas idénticas («good») escritas por personas distintas.
    """
    valid = reviews.dropna(subset=["review_text", "rating"])
    valid = valid.loc[valid["review_text"].str.strip().ne("")]
    keys = pd.DataFrame({name: normalize_key(valid[name]) for name in DUPLICATE_KEY})
    return valid.loc[~keys.duplicated()].reset_index(drop=True)


def impute_missing(reviews: pd.DataFrame) -> pd.DataFrame:
    """Imputa los atributos auxiliares según el significado de cada ausencia.

    - ``product_name``: nombre conocido de otro registro con el mismo producto.
    - ``helpful_votes``: mediana, robusta ante la fuerte asimetría.
    - ``recommended``: categoría propia, porque la ausencia depende de la tienda.
    - ``review_title``: cadena vacía.
    """
    known_names = reviews.groupby("product_id")["product_name"].transform("first")
    return reviews.assign(
        product_name=reviews["product_name"].fillna(known_names).fillna("Desconocido"),
        helpful_votes=reviews["helpful_votes"].fillna(
            reviews["helpful_votes"].median()
        ),
        recommended=reviews["recommended"].str.lower().fillna("desconocido"),
        review_title=reviews["review_title"].fillna(""),
    )


def add_features(reviews: pd.DataFrame, negative_max_rating: int) -> pd.DataFrame:
    """Añade procedencia, polaridad y longitud de la reseña.

    Args:
        reviews: Reseñas sin duplicados y con atributos imputados.
        negative_max_rating: Calificación máxima considerada negativa o neutra.
    """
    urls = reviews["source_urls"].fillna("")
    word_count = reviews["review_text"].str.count(r"\S+").astype("int64")
    return reviews.assign(
        source=np.select(
            [
                urls.str.contains("bestbuy.com", regex=False).to_numpy(dtype=bool),
                urls.str.contains("amazon.", regex=False).to_numpy(dtype=bool),
            ],
            ["BestBuy", "Amazon"],
            default="Otra",
        ),
        is_positive=(reviews["rating"] > negative_max_rating).astype("int64"),
        polarity=np.where(reviews["rating"] > negative_max_rating, POSITIVE, NEGATIVE),
        word_count=word_count,
        log_words=np.log2(word_count + 1),
    )


def iqr_upper_bound(values: pd.Series[float]) -> float:
    """Límite superior de Tukey: ``Q3 + 1.5 · IQR``."""
    q1, q3 = np.quantile(values.to_numpy(dtype=float), [0.25, 0.75])
    return float(q3 + 1.5 * (q3 - q1))


def winsorize_upper(values: pd.Series[float], quantile: float) -> pd.Series[float]:
    """Recorta los valores extremos superiores al cuantil indicado."""
    return values.clip(upper=float(values.quantile(quantile)))


def summarize_outliers(
    reviews: pd.DataFrame, columns: list[str], quantile: float
) -> pd.DataFrame:
    """Resume los outliers por Tukey y el efecto de la winsorización."""
    rows = []
    for column in columns:
        values = reviews[column].astype(float)
        bound = iqr_upper_bound(values)
        rows.append(
            {
                "variable": column,
                "límite_tukey": bound,
                "outliers": int((values > bound).sum()),
                "outliers_%": 100 * float((values > bound).mean()),
                "máximo": float(values.max()),
                "máximo_winsorizado": float(winsorize_upper(values, quantile).max()),
            }
        )
    return pd.DataFrame(rows).set_index("variable")


def clean_reviews(
    raw: pd.DataFrame, negative_max_rating: int, winsor_quantile: float
) -> pd.DataFrame:
    """Ejecuta la limpieza completa sobre los datos crudos."""
    reviews = (
        raw.pipe(drop_invalid_and_duplicates)
        .pipe(impute_missing)
        .pipe(add_features, negative_max_rating=negative_max_rating)
    )
    return reviews.assign(
        word_count_wins=winsorize_upper(
            reviews["word_count"].astype(float), winsor_quantile
        ),
        helpful_votes_wins=winsorize_upper(reviews["helpful_votes"], winsor_quantile),
    )
