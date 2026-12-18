"""Procesamiento modular de texto: normalización, tokenización y filtrado."""

import html
import re
from typing import Final

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_PATTERN: Final = re.compile(r"https?://\S+|www\.\S+")
# «4 stars» o «five star» revelan la etiqueta: se eliminan para evitar fuga.
STAR_RATING_PATTERN: Final = re.compile(
    r"\b(?:[0-5](?:\.\d)?|zero|one|two|three|four|five)"
    r"(?:\s*(?:/|out of)\s*(?:5|five))?[\s-]*stars?\b"
)
TOKEN_PATTERN: Final = re.compile(r"[a-z]{2,}")
CONTRACTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("can't", "can not"),
    ("cannot", "can not"),
    ("won't", "will not"),
    ("n't", " not"),
)
# Palabras que sklearn trata como vacías, pero que cambian el sentimiento.
SENTIMENT_WORDS: Final = frozenset(
    {"but", "however", "never", "no", "none", "nor", "not", "nothing", "too", "without"}
)
STOP_WORDS: Final[frozenset[str]] = frozenset(ENGLISH_STOP_WORDS) - SENTIMENT_WORDS


def normalize_text(text: str) -> str:
    """Normaliza HTML, URL, contracciones y menciones explícitas de estrellas."""
    result = html.unescape(text).lower().replace("\u2019", "'")
    result = URL_PATTERN.sub(" ", result)
    result = STAR_RATING_PATTERN.sub(" ", result)
    for contraction, expansion in CONTRACTIONS:
        result = result.replace(contraction, expansion)
    return result


def tokenize(text: str) -> list[str]:
    """Extrae palabras alfabéticas de al menos dos letras."""
    return TOKEN_PATTERN.findall(text)


def remove_stop_words(tokens: list[str]) -> list[str]:
    """Descarta palabras vacías y conserva las negaciones."""
    return [token for token in tokens if token not in STOP_WORDS]


def preprocess(text: str) -> str:
    """Encadena normalización, tokenización y filtrado de una reseña."""
    return " ".join(remove_stop_words(tokenize(normalize_text(text))))


def add_model_text(reviews: pd.DataFrame) -> pd.DataFrame:
    """Añade ``model_text`` y descarta reseñas sin ningún token útil.

    Las transformaciones no aprenden nada de los datos, así que pueden aplicarse
    antes de la partición. TF-IDF, en cambio, se ajusta solo con entrenamiento.
    """
    processed = reviews.assign(model_text=reviews["review_text"].map(preprocess))
    return processed.loc[processed["model_text"].ne("")].reset_index(drop=True)
