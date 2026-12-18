# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Análisis de sentimientos y valoración en reseñas de productos
#
# **Universidad Nacional del Callao** · Programación, Estadística y Analítica de Datos
#
# **Tema 2 · Grupo 4**
#
# - Hernandez Albia, Luis Alberto Junior
# - Moya Rodriguez, Adrian Enrique
# - Olivera Goicochea, Juan Carlos
# - Tamay Muñoz, Anali
# - Pazos Quispe, Carlos Eduardo
# - Guillen Zegarra, Wilfredo
# - Collantes Garcia, Walter Antonio
#
# **Objetivo.** Determinar la relación entre el contenido textual de las reseñas y la
# calificación otorgada, clasificando opiniones positivas (4–5 estrellas) frente a
# negativas/neutras (1–3 estrellas).
#
# **Dataset.** [Consumer Reviews of Amazon Products](https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products)
# (Datafiniti, Kaggle).
#
# **Flujo de trabajo**
#
# 1. Configuración y carga
# 2. Limpieza: duplicados, imputación y outliers
# 3. Análisis exploratorio visual
# 4. Procesamiento de texto
# 5. Inferencia estadística
# 6. Modelado predictivo
# 7. Evaluación
# 8. Conclusiones y limitaciones
#
# El cuaderno es autocontenido: en Colab basta con **Entorno de ejecución → Ejecutar
# todo**. Descarga los datos automáticamente y no requiere credenciales.

# %% [markdown]
# ## 1. Configuración y carga

# %%
from __future__ import annotations

from importlib.metadata import version

import numpy as np
import pandas as pd
from IPython.display import display

from review_sentiment.cleaning import clean_reviews, summarize_outliers
from review_sentiment.config import ProjectConfig
from review_sentiment.data import download_dataset, load_reviews
from review_sentiment.inference import (
    add_length_group,
    adjusted_residuals,
    chi_square_by_source,
    fit_length_logit,
    stratified_permutation_test,
)
from review_sentiment.modeling import (
    bootstrap_auc,
    evaluate_models,
    fit_models,
    split_reviews,
    top_terms,
)
from review_sentiment.plots import (
    format_count,
    format_decimal,
    format_percent,
    plot_confusion,
    plot_confusion_interactive,
    plot_length_by_source,
    plot_length_distribution,
    plot_monthly_rate,
    plot_negative_rate,
    plot_null_distribution,
    plot_outliers,
    plot_rating_distribution,
    plot_roc,
    plot_top_terms,
)
from review_sentiment.report import ChartSection, export_report
from review_sentiment.text import add_model_text

# %%
# inline: config

# %%
CONFIG = ProjectConfig()
pd.set_option("display.max_columns", 30, "display.precision", 4)
for package in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "plotly"):
    print(f"{package:<14}{version(package)}")

# %%
# inline: data

# %%
download_dataset(CONFIG.data_dir)
raw_reviews = load_reviews(CONFIG.data_dir)
print(f"Filas: {raw_reviews.shape[0]:,} · Columnas: {raw_reviews.shape[1]}")
display(raw_reviews.head(3))

# %% [markdown]
# ## 2. Limpieza de datos
#
# | Problema | Decisión | Motivo |
# |---|---|---|
# | Los tres archivos se solapan | Eliminar repetidos por texto, título y usuario | Inflarían la muestra y los p-valores |
# | Calificación o texto ausentes | Eliminar la fila | Son la variable objetivo y el predictor: imputarlos inventaría datos |
# | Nombre de producto ausente | Imputar con el nombre del mismo `product_id`; si no existe, «Desconocido» | Se recupera el dato real cuando otra fila lo contiene, sin inventarlo |
# | Votos de utilidad ausentes | Imputar la mediana | Robusta ante la asimetría |
# | Recomendación ausente | Categoría `desconocido` | La ausencia depende de la tienda |
# | Longitudes extremas | Winsorizar al percentil 99 y usar log2 | Son reseñas reales: se limita su influencia sin borrarlas |

# %%
# inline: cleaning

# %%
reviews = clean_reviews(raw_reviews, CONFIG.negative_max_rating, CONFIG.winsor_quantile)
missing = pd.DataFrame(
    {
        "antes_%": 100 * raw_reviews.isna().mean(),
        "después_%": 100 * reviews[raw_reviews.columns].isna().mean(),
    }
)
print(f"Reseñas únicas: {len(reviews):,} de {len(raw_reviews):,} filas originales")
display(missing.round(2))

# %% [markdown]
# Las pocas fechas y usuarios que siguen ausentes no se imputan. No intervienen en
# la inferencia ni en los modelos, y la serie mensual simplemente los omite.

# %%
display(
    summarize_outliers(
        reviews, ["word_count", "helpful_votes"], CONFIG.winsor_quantile
    ).round(2)
)

# %% [markdown]
# ## 3. Análisis exploratorio visual

# %%
# inline: modeling

# %%
# inline: plots

# %%
outliers_figure = plot_outliers(reviews)

# %% [markdown]
# La longitud tiene una cola derecha muy larga. El logaritmo la vuelve casi simétrica,
# por lo que es la escala usada en la inferencia.

# %%
rating_figure = plot_rating_distribution(reviews)
rating_figure.show()

# %% [markdown]
# Solo alrededor del 8 % de las reseñas son negativas o neutras. Un modelo que siempre
# respondiera «positiva» acertaría cerca del 92 %: **la exactitud no sirve como métrica
# principal**.

# %%
length_figure = plot_length_distribution(reviews)
length_figure.show()

# %%
source_figure = plot_length_by_source(reviews)

# %%
monthly_figure = plot_monthly_rate(reviews)
monthly_figure.show()

# %% [markdown]
# La tienda de origen importa. Las reseñas de Amazon son más cortas y, a la vez, más
# negativas que las de BestBuy. Es una **variable de confusión** para la relación entre
# longitud y polaridad, por lo que la inferencia debe controlarla.

# %% [markdown]
# ## 4. Procesamiento de texto
#
# Cada paso es una función pura: normalización → tokenización → filtrado de palabras
# vacías. La vectorización TF-IDF se ajusta después, dentro del *pipeline* de cada
# modelo, para no aprender del conjunto de prueba. Dos decisiones relevantes:
#
# - **Se conservan las negaciones** («not», «never»), que las listas habituales de
#   palabras vacías eliminan.
# - **Se evita la fuga de la etiqueta.** No se usan los títulos, porque miles dicen
#   literalmente «Five Stars» o «Four Stars», y se borran esas menciones del texto.

# %%
# inline: text

# %%
corpus = add_model_text(reviews)
print(f"Reseñas con tokens útiles: {len(corpus):,} de {len(reviews):,}")
display(corpus[["review_text", "model_text", "rating"]].sample(4, random_state=7))

# %% [markdown]
# ## 5. Inferencia estadística
#
# - **H₀:** la longitud de la reseña y la polaridad de la calificación son independientes.
# - **H₁:** existe asociación entre ambas.
#
# Se usa α = 0.05 y tres enfoques complementarios: Chi-cuadrado, permutación y
# regresión logística explicativa.

# %%
# inline: inference

# %% [markdown]
# ### 5.1 Prueba Chi-cuadrado
#
# Contrasta cuartiles de longitud frente a polaridad. Se repite por tienda, se corrige
# por comparaciones múltiples (Holm) y se acompaña de la V de Cramér, porque con miles
# de datos casi cualquier diferencia resulta significativa.

# %%
reviews = add_length_group(reviews)
display(chi_square_by_source(reviews, CONFIG.alpha))
display(adjusted_residuals(reviews).round(2))

# %%
rate_figure = plot_negative_rate(reviews)
rate_figure.show()

# %% [markdown]
# ### 5.2 Prueba de permutación
#
# No exige normalidad. La versión simple permuta las etiquetas entre todas las
# reseñas; la estratificada, solo dentro de cada tienda, y así elimina la confusión.

# %%
log_words = reviews["log_words"].to_numpy(dtype=np.float64)
is_negative = reviews["is_positive"].eq(0).to_numpy(dtype=bool)
simple_test = stratified_permutation_test(
    log_words,
    is_negative,
    np.full(len(reviews), "todas"),
    CONFIG.n_permutations,
    CONFIG.seed,
)
stratified_test = stratified_permutation_test(
    log_words,
    is_negative,
    reviews["source"].to_numpy(dtype=str),
    CONFIG.n_permutations,
    CONFIG.seed,
)
display(
    pd.DataFrame(
        {
            "diferencia_log2": [simple_test.statistic, stratified_test.statistic],
            "p_valor": [simple_test.p_value, stratified_test.p_value],
        },
        index=["Simple", "Estratificada por tienda"],
    )
)
null_figure = plot_null_distribution(
    stratified_test.null_distribution, stratified_test.statistic
)
null_figure.show()

# %% [markdown]
# ### 5.3 Regresión logística explicativa
#
# Cuantifica el efecto: cuánto cambian las *odds* de que una opinión sea
# negativa/neutra cuando la reseña tiene aproximadamente el doble de palabras.

# %%
display(fit_length_logit(reviews))

# %% [markdown]
# **Interpretación.** Se rechaza H₀: las reseñas más largas son con mayor frecuencia
# negativas o neutras. Duplicar la longitud aumenta las *odds* cerca de un 36 % sin
# ajustar y cerca de un 50 % al controlar por tienda. La procedencia, por tanto,
# **atenuaba** la relación. El tamaño del efecto global es pequeño (V de Cramér ≈ 0.10)
# y mayor en Amazon (≈ 0.21): la longitud informa, pero no basta para clasificar.

# %% [markdown]
# ## 6. Modelado predictivo
#
# - **Partición 80/20** estratificada y agrupada por texto: ninguna reseña idéntica
#   aparece a la vez en entrenamiento y prueba.
# - **Hiperparámetros** elegidos por validación cruzada de 5 pliegues según ROC-AUC.
# - **Umbral de decisión** elegido con predicciones fuera de muestra del entrenamiento
#   para maximizar el F1 macro, dado el desbalance de clases.
# - El conjunto de prueba se usa una sola vez, al final.

# %%
train, test = split_reviews(corpus, CONFIG.test_size, CONFIG.seed)
models = fit_models(train, test, CONFIG)
y_test = test["is_positive"].to_numpy(dtype=np.int64)
print(f"Entrenamiento: {len(train):,} · Prueba: {len(test):,}")
display(
    pd.DataFrame(
        {
            name: {
                "AUC_validación": round(model.cv_auc, 4),
                "umbral": round(model.threshold, 4),
                "hiperparámetros": str(model.best_params),
            }
            for name, model in models.items()
        }
    ).T
)

# %% [markdown]
# ## 7. Evaluación en el conjunto de prueba

# %%
display(evaluate_models(models, y_test).round(3))
display(bootstrap_auc(models, y_test, CONFIG.n_bootstrap, CONFIG.seed).round(4))

# %%
roc_figure = plot_roc(models, y_test)
roc_figure.show()

# %%
confusion_figure = plot_confusion(models, y_test)

# %%
terms_figure = plot_top_terms(
    top_terms(models["Regresión Logística (L2)"].pipeline, n_terms=15)
)
terms_figure.show()

# %% [markdown]
# ### Informe interactivo
#
# Reúne los gráficos en páginas HTML con su explicación. El panel general queda en
# `reports/figures/index.html` y funciona sin conexión.

# %%
# inline: report

# %%
metrics = evaluate_models(models, y_test).astype(float)
auc: dict[str, float] = dict(zip(models, metrics["ROC_AUC"].iloc[1:], strict=True))
detected: dict[str, float] = dict(
    zip(models, 100 * metrics["sensibilidad_negativa"].iloc[1:], strict=True)
)
logistic, naive_bayes = "Regresión Logística (L2)", "Naive Bayes Multinomial"
negative_share = 100 * float(is_negative.mean())
median_words = reviews.groupby("polarity")["word_count"].median()
longest = reviews.loc[reviews["length_group"].eq("Q4 (larga)")]
longest_rate = 100 * (1 - longest.groupby("source")["is_positive"].mean())
months = monthly_figure.data[0].y
sections = [
    ChartSection(
        "01_calificaciones",
        rating_figure,
        {
            "Positivas": format_percent(100 - negative_share),
            "Negativas o neutras": format_percent(negative_share),
            "Reseñas únicas": format_count(len(reviews)),
        },
    ),
    ChartSection(
        "02_longitud_polaridad",
        length_figure,
        {
            f"Mediana de palabras, {str(name).lower()}": format_decimal(value, 0)
            for name, value in median_words.items()
        },
    ),
    ChartSection(
        "03_evolucion_mensual",
        monthly_figure,
        {
            "Mes más bajo": format_percent(float(np.min(months))),
            "Mes más alto": format_percent(float(np.max(months))),
        },
    ),
    ChartSection(
        "04_negativas_por_longitud",
        rate_figure,
        {
            f"Críticas entre las más largas, {store}": format_percent(
                float(longest_rate[store])
            )
            for store in ("Amazon", "BestBuy")
        },
    ),
    ChartSection(
        "05_permutacion",
        null_figure,
        {
            "Diferencia observada": format_decimal(stratified_test.statistic, 2),
            "Valor p": format_decimal(stratified_test.p_value, 4),
            "Permutaciones": format_count(CONFIG.n_permutations),
        },
    ),
    ChartSection(
        "06_curva_roc",
        roc_figure,
        {
            "AUC, regresión logística": format_decimal(auc[logistic]),
            "AUC, Naive Bayes": format_decimal(auc[naive_bayes]),
        },
    ),
    ChartSection(
        "08_matrices_confusion",
        plot_confusion_interactive(models, y_test),
        {
            "Negativas detectadas, regresión logística": format_percent(
                detected[logistic]
            ),
            "Negativas detectadas, Naive Bayes": format_percent(detected[naive_bayes]),
        },
    ),
    ChartSection("07_terminos", terms_figure, {}),
]
report_path = export_report(
    sections,
    {
        "Reseñas únicas": format_count(len(reviews)),
        "Opiniones positivas": format_percent(100 - negative_share),
        "AUC del mejor modelo": format_decimal(auc[logistic]),
        "Negativas detectadas": format_percent(detected[logistic]),
    },
    CONFIG.figures_dir,
)
print(f"Informe interactivo: {report_path}")

# %% [markdown]
# ## 8. Conclusiones y limitaciones
#
# **Conclusiones**
#
# 1. El texto predice bien la polaridad: ambos modelos rondan un ROC-AUC de 0.90 sin
#    usar títulos ni menciones de estrellas.
# 2. La regresión logística supera a Naive Bayes por un margen pequeño, aunque el
#    intervalo de confianza de la diferencia no incluye el cero.
# 3. La longitud se asocia de forma significativa con la polaridad, con un efecto
#    pequeño que se refuerza al controlar por tienda.
# 4. Los términos con más peso son interpretables: «not», «slow» y «returned» frente a
#    «great», «love» y «easy».
#
# **Limitaciones**
#
# - Detectar opiniones negativas sigue siendo difícil: con el umbral elegido se
#   identifica en torno al 58 % y cerca del 40 % de las alertas son falsas.
# - Los datos son observacionales: hay asociación, no causalidad.
# - Casi todos los productos son de marcas de Amazon y los textos están en inglés, por
#   lo que los resultados no se generalizan a otros catálogos o idiomas.
# - Las reseñas de 3 estrellas son ambiguas y se agrupan con las negativas, según el
#   enunciado.
