"""Inferencia estadística sobre longitud y polaridad de las reseñas."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PermutationResult:
    """Resultado de una prueba de permutación bilateral."""

    statistic: float
    p_value: float
    null_distribution: FloatArray


def add_length_group(reviews: pd.DataFrame) -> pd.DataFrame:
    """Divide la longitud en cuartiles para la prueba Chi-cuadrado."""
    labels = ["Q1 (corta)", "Q2", "Q3", "Q4 (larga)"]
    return reviews.assign(
        length_group=pd.qcut(reviews["word_count"], q=4, labels=labels)
    )


def cramers_v(chi2: float, n_obs: int, shape: tuple[int, int]) -> float:
    """Tamaño del efecto de una tabla de contingencia, entre 0 y 1."""
    return float(np.sqrt(chi2 / (n_obs * (min(shape) - 1))))


def chi_square_by_source(reviews: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Prueba longitud por polaridad, global y por tienda, con corrección de Holm."""
    subsets = {"Global": reviews} | {
        source: reviews.loc[reviews["source"].eq(source)]
        for source in ("BestBuy", "Amazon")
    }
    rows = []
    for name, subset in subsets.items():
        table = pd.crosstab(subset["length_group"], subset["polarity"])
        result = stats.chi2_contingency(table.to_numpy())
        rows.append(
            {
                "muestra": name,
                "n": len(subset),
                "chi2": float(result.statistic),
                "gl": int(result.dof),
                "p_valor": float(result.pvalue),
                "esperada_mínima": float(np.min(result.expected_freq)),
                "V_Cramér": cramers_v(
                    float(result.statistic), len(subset), (table.shape[0], 2)
                ),
            }
        )
    summary = pd.DataFrame(rows).set_index("muestra")
    reject, adjusted, _, _ = multipletests(
        summary["p_valor"], alpha=alpha, method="holm"
    )
    return summary.assign(p_holm=adjusted, rechaza_H0=reject)


def adjusted_residuals(reviews: pd.DataFrame) -> pd.DataFrame:
    """Residuos ajustados: |r| > 1.96 señala las celdas que causan la asociación."""
    table = pd.crosstab(reviews["length_group"], reviews["polarity"])
    observed = table.to_numpy(dtype=float)
    total = observed.sum()
    row_share = observed.sum(axis=1, keepdims=True) / total
    column_share = observed.sum(axis=0, keepdims=True) / total
    expected = row_share * column_share * total
    residuals = (observed - expected) / np.sqrt(
        expected * (1 - row_share) * (1 - column_share)
    )
    return pd.DataFrame(residuals, index=table.index, columns=table.columns)


def stratified_permutation_test(
    values: FloatArray,
    is_group: npt.NDArray[np.bool_],
    strata: npt.NDArray[np.str_] | npt.NDArray[np.object_],
    n_permutations: int,
    seed: int,
) -> PermutationResult:
    """Compara medias permutando las etiquetas solo dentro de cada estrato.

    Al restar la media de cada estrato, el estadístico mide la diferencia entre
    grupos sin la contribución de la procedencia.

    Args:
        values: Variable numérica, por ejemplo la longitud logarítmica.
        is_group: Máscara del grupo de interés.
        strata: Estrato de cada observación. Uno solo equivale a la prueba simple.
        n_permutations: Número de permutaciones aleatorias.
        seed: Semilla del generador.

    Returns:
        Diferencia de medias observada, p-valor y distribución nula.
    """
    rng = np.random.default_rng(seed)
    n_group = int(is_group.sum())
    n_rest = is_group.size - n_group
    group_sums = np.zeros(n_permutations)
    centered = np.empty_like(values, dtype=np.float64)
    for stratum in np.unique(strata):
        mask = strata == stratum
        centered[mask] = values[mask] - values[mask].mean()
        size = int(is_group[mask].sum())
        pool = centered[mask]
        group_sums += np.fromiter(
            (
                rng.choice(pool, size=size, replace=False, shuffle=False).sum()
                for _ in range(n_permutations)
            ),
            dtype=np.float64,
            count=n_permutations,
        )
    # Los valores centrados suman cero: la suma del resto es la opuesta.
    scale = 1 / n_group + 1 / n_rest
    null = group_sums * scale
    observed = float(centered[is_group].sum() * scale)
    extreme = int((np.abs(null) >= abs(observed)).sum())
    return PermutationResult(observed, (extreme + 1) / (n_permutations + 1), null)


def fit_length_logit(reviews: pd.DataFrame) -> pd.DataFrame:
    """Odds ratio de opinión negativa al duplicar la longitud, con y sin ajuste.

    Se usan errores estándar robustos (HC1).
    """
    sample = reviews.assign(is_negative=1 - reviews["is_positive"])
    formulas = {
        "Sin ajustar": "is_negative ~ log_words",
        "Ajustado por tienda": "is_negative ~ log_words + C(source)",
    }
    rows = []
    for name, formula in formulas.items():
        fitted = smf.logit(formula, data=sample).fit(disp=False, cov_type="HC1")
        lower, upper = np.exp(fitted.conf_int().loc["log_words"])
        rows.append(
            {
                "modelo": name,
                "odds_ratio": float(np.exp(fitted.params["log_words"])),
                "IC95_inf": float(lower),
                "IC95_sup": float(upper),
                "p_valor": float(fitted.pvalues["log_words"]),
                "AIC": float(fitted.aic),
            }
        )
    return pd.DataFrame(rows).set_index("modelo")
