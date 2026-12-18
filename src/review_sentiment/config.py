"""Configuración central: rutas, semilla y parámetros analíticos."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Parámetros inmutables que gobiernan todo el análisis."""

    seed: int = 42
    alpha: float = 0.05
    negative_max_rating: int = 3
    winsor_quantile: float = 0.99
    test_size: float = 0.20
    cv_folds: int = 5
    n_permutations: int = 5_000
    n_bootstrap: int = 1_000
    data_dir: Path = Path("data/raw")
    figures_dir: Path = Path("reports/figures")


DATASET_URL: Final = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "datafiniti/consumer-reviews-of-amazon-products"
)
DATASET_FILES: Final[tuple[str, ...]] = (
    "1429_1.csv",
    "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv",
    "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv",
)

NEGATIVE: Final = "Negativa/Neutra"
POSITIVE: Final = "Positiva"

# Paleta categórica segura para daltonismo; el color sigue siempre a la entidad.
POLARITY_COLORS: Final[dict[str, str]] = {POSITIVE: "#257de0", NEGATIVE: "#f47230"}
SOURCE_COLORS: Final[dict[str, str]] = {"BestBuy": "#6a4ce2", "Amazon": "#00b894"}
MODEL_COLORS: Final[dict[str, str]] = {
    "Naive Bayes Multinomial": "#f2a600",
    "Regresión Logística (L2)": "#008a17",
}
