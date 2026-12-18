"""Descarga y carga tipada del dataset de Kaggle."""

import shutil
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pandas as pd

from review_sentiment.config import DATASET_FILES, DATASET_URL

COLUMN_NAMES: Final[dict[str, str]] = {
    "id": "product_id",
    "name": "product_name",
    "reviews.date": "review_date",
    "reviews.doRecommend": "recommended",
    "reviews.numHelpful": "helpful_votes",
    "reviews.rating": "rating",
    "reviews.sourceURLs": "source_urls",
    "reviews.text": "review_text",
    "reviews.title": "review_title",
    "reviews.username": "username",
}


def download_dataset(data_dir: Path, files: Sequence[str] = DATASET_FILES) -> None:
    """Descarga el dataset público solo si falta algún archivo.

    Args:
        data_dir: Carpeta de destino de los CSV.
        files: Nombres de los CSV que se extraen del ZIP.
    """
    if all((data_dir / name).exists() for name in files):
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "dataset.zip"
    with (
        urllib.request.urlopen(DATASET_URL, timeout=120) as response,  # noqa: S310
        archive_path.open("wb") as target,
    ):
        shutil.copyfileobj(response, target)
    with zipfile.ZipFile(archive_path) as archive:
        for name in files:
            archive.extract(name, data_dir)
    archive_path.unlink()


def load_reviews(data_dir: Path, files: Sequence[str] = DATASET_FILES) -> pd.DataFrame:
    """Lee los CSV, conserva las columnas útiles y las une en una sola tabla.

    Args:
        data_dir: Carpeta que contiene los CSV.
        files: Nombres de los CSV que se concatenan.

    Returns:
        Tabla con una fila por reseña y la columna ``source_file`` de procedencia.
    """
    frames = [
        pd.read_csv(
            data_dir / name,
            usecols=list(COLUMN_NAMES),
            dtype=dict.fromkeys(COLUMN_NAMES, "string"),
            encoding="utf-8-sig",
        ).assign(source_file=name)
        for name in files
    ]
    reviews = pd.concat(frames, ignore_index=True).rename(columns=COLUMN_NAMES)
    return reviews.assign(
        rating=pd.to_numeric(reviews["rating"], errors="coerce").astype("float64"),
        helpful_votes=pd.to_numeric(reviews["helpful_votes"], errors="coerce").astype(
            "float64"
        ),
        review_date=pd.to_datetime(
            reviews["review_date"], format="ISO8601", errors="coerce", utc=True
        ),
    )
