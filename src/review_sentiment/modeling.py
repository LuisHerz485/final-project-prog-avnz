"""Modelado predictivo: partición, ajuste, umbral y evaluación."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from review_sentiment.config import ProjectConfig

IntArray = npt.NDArray[np.int64]
ProbabilityArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FittedModel:
    """Modelo ajustado con su umbral y sus predicciones de prueba."""

    name: str
    pipeline: Pipeline
    best_params: dict[str, Any]
    cv_auc: float
    threshold: float
    test_scores: ProbabilityArray

    @property
    def test_predictions(self) -> IntArray:
        """Clases predichas: 1 si la probabilidad de positiva supera el umbral."""
        return (self.test_scores >= self.threshold).astype(np.int64)


def split_reviews(
    reviews: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parte los datos de forma estratificada sin compartir textos idénticos."""
    splitter = StratifiedGroupKFold(
        n_splits=round(1 / test_size), shuffle=True, random_state=seed
    )
    train_index, test_index = next(
        splitter.split(reviews, reviews["is_positive"], groups=reviews["model_text"])
    )
    return (
        reviews.iloc[train_index].reset_index(drop=True),
        reviews.iloc[test_index].reset_index(drop=True),
    )


def build_vectorizer() -> TfidfVectorizer:
    """TF-IDF sobre los tokens que ya produjo el preprocesamiento."""
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=r"\S+",  # noqa: S106
        min_df=3,
        sublinear_tf=True,
    )


def regularization_grid(strengths: list[float]) -> dict[str, list[Any]]:
    """Traduce la intensidad L2 al parámetro de la versión instalada de sklearn.

    Desde scikit-learn 1.10 se usa ``alpha``; antes, su inverso ``C``.
    """
    if "alpha" in LogisticRegression().get_params():
        return {"model__alpha": strengths}
    return {"model__C": [1 / strength for strength in strengths]}


def build_searches(cv: StratifiedGroupKFold, seed: int) -> dict[str, GridSearchCV]:
    """Define las búsquedas de hiperparámetros de ambos modelos."""
    ngrams = [(1, 1), (1, 2)]
    candidates: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "Naive Bayes Multinomial": (
            MultinomialNB(),
            {"model__alpha": [0.03, 0.1, 0.3, 1.0]},
        ),
        "Regresión Logística (L2)": (
            LogisticRegression(
                class_weight="balanced",
                max_iter=1_000,
                random_state=seed,
            ),
            regularization_grid([0.1, 0.3, 1.0, 3.0, 10.0]),
        ),
    }
    return {
        name: GridSearchCV(
            Pipeline([("tfidf", build_vectorizer()), ("model", estimator)]),
            {"tfidf__ngram_range": ngrams, **grid},
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        )
        for name, (estimator, grid) in candidates.items()
    }


def choose_threshold(y_true: IntArray, scores: ProbabilityArray) -> float:
    """Elige el umbral que maximiza el F1 macro."""
    grid = np.unique(np.quantile(scores, np.linspace(0.005, 0.5, 200)))
    macro_f1 = [
        f1_score(y_true, scores >= threshold, average="macro") for threshold in grid
    ]
    return float(grid[int(np.argmax(macro_f1))])


def fit_models(
    train: pd.DataFrame, test: pd.DataFrame, config: ProjectConfig
) -> dict[str, FittedModel]:
    """Ajusta los modelos; la prueba solo se usa para puntuar al final.

    El umbral se elige con predicciones fuera de muestra del entrenamiento.
    """
    cv = StratifiedGroupKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=config.seed
    )
    features, groups = train["model_text"], train["model_text"]
    target = train["is_positive"].to_numpy(dtype=np.int64)
    models = {}
    for name, search in build_searches(cv, config.seed).items():
        search.fit(features, target, groups=groups)
        out_of_fold = cross_val_predict(
            search.best_estimator_,
            features,
            target,
            groups=groups,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        models[name] = FittedModel(
            name=name,
            pipeline=search.best_estimator_,
            best_params=search.best_params_,
            cv_auc=float(search.best_score_),
            threshold=choose_threshold(target, out_of_fold),
            test_scores=search.predict_proba(test["model_text"])[:, 1],
        )
    return models


def classification_metrics(
    y_true: IntArray, y_pred: IntArray, scores: ProbabilityArray
) -> dict[str, float]:
    """Métricas globales y de la clase minoritaria (negativa/neutra = 0)."""
    return {
        "ROC_AUC": float(roc_auc_score(y_true, scores)),
        "AP_negativa": float(average_precision_score(1 - y_true, 1 - scores)),
        "F1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "exactitud": float(accuracy_score(y_true, y_pred)),
        "exactitud_balanceada": float(balanced_accuracy_score(y_true, y_pred)),
        "precisión_negativa": float(
            precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "sensibilidad_negativa": float(recall_score(y_true, y_pred, pos_label=0)),
    }


def evaluate_models(models: dict[str, FittedModel], y_true: IntArray) -> pd.DataFrame:
    """Compara los modelos con una referencia que siempre predice «positiva»."""
    constant = np.ones(y_true.size)
    rows = {
        "Referencia (mayoría)": classification_metrics(
            y_true, constant.astype(np.int64), constant
        )
    }
    for name, model in models.items():
        rows[name] = classification_metrics(
            y_true, model.test_predictions, model.test_scores
        )
    return pd.DataFrame.from_dict(rows, orient="index")


def bootstrap_auc(
    models: dict[str, FittedModel], y_true: IntArray, n_bootstrap: int, seed: int
) -> pd.DataFrame:
    """IC del 95 % del AUC de cada modelo y de su diferencia pareada."""
    rng = np.random.default_rng(seed)
    first, second = models.values()
    samples = np.empty((n_bootstrap, 2))
    for row in range(n_bootstrap):
        index = rng.integers(0, y_true.size, y_true.size)
        samples[row] = [
            roc_auc_score(y_true[index], model.test_scores[index])
            for model in (first, second)
        ]
    point = np.array([roc_auc_score(y_true, m.test_scores) for m in (first, second)])
    all_samples = np.column_stack([samples, samples[:, 1] - samples[:, 0]])
    lower, upper = np.quantile(all_samples, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "estimación": [*point, point[1] - point[0]],
            "IC95_inf": lower,
            "IC95_sup": upper,
        },
        index=[first.name, second.name, f"Diferencia ({second.name} - {first.name})"],
    )


def confusion_table(y_true: IntArray, y_pred: IntArray) -> IntArray:
    """Matriz de confusión con filas reales y columnas predichas (0, 1)."""
    return np.asarray(confusion_matrix(y_true, y_pred, labels=[0, 1]), dtype=np.int64)


def top_terms(pipeline: Pipeline, n_terms: int) -> pd.DataFrame:
    """Términos con mayor peso hacia cada polaridad en la regresión logística."""
    weights = pd.DataFrame(
        {
            "término": pipeline.named_steps["tfidf"].get_feature_names_out(),
            "coeficiente": pipeline.named_steps["model"].coef_[0],
        }
    ).sort_values("coeficiente", ignore_index=True)
    return pd.concat([weights.head(n_terms), weights.tail(n_terms)], ignore_index=True)
