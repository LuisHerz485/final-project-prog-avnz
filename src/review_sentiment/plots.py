"""Gráficos interactivos (Plotly Express) y estáticos (Seaborn)."""

from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score, roc_curve

from review_sentiment.config import (
    MODEL_COLORS,
    NEGATIVE,
    POLARITY_COLORS,
    POSITIVE,
    SOURCE_COLORS,
)
from review_sentiment.modeling import FittedModel, confusion_table

INK: Final = "#191919"
MUTED: Final = "#666666"
GRID: Final = "#e6e6e6"
BLUE: Final = "#257de0"


def style_figure(figure: go.Figure, title: str) -> go.Figure:
    """Aplica el estilo común: fondo blanco, rejilla tenue y texto neutro."""
    figure.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.01, "font": {"size": 17, "color": INK}},
        font={"family": "Arial, sans-serif", "size": 13, "color": MUTED},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        margin={"l": 70, "r": 40, "t": 100, "b": 60},
        height=460,
        bargap=0.25,
        separators=",.",
        hoverlabel={"font": {"size": 14}},
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def format_percent(value: float) -> str:
    """Porcentaje con coma decimal: ``8.14`` se muestra como ``8,1 %``."""
    return f"{value:.1f} %".replace(".", ",")


def format_count(value: int) -> str:
    """Entero con punto de millares: ``8520`` se muestra como ``8.520``."""
    return f"{value:,}".replace(",", ".")


def format_decimal(value: float, digits: int = 3) -> str:
    """Número con coma decimal."""
    return f"{value:.{digits}f}".replace(".", ",")


def plot_rating_distribution(reviews: pd.DataFrame) -> go.Figure:
    """Distribución de calificaciones, coloreada por polaridad."""
    counts = reviews.groupby(["rating", "polarity"], as_index=False).size()
    counts["porcentaje"] = 100 * counts["size"] / counts["size"].sum()
    counts["etiqueta"] = counts["porcentaje"].map(format_percent)
    figure = px.bar(
        counts,
        x="rating",
        y="porcentaje",
        color="polarity",
        text="etiqueta",
        hover_data={"size": ":,", "etiqueta": False, "porcentaje": ":.2f"},
        color_discrete_map=POLARITY_COLORS,
        labels={
            "rating": "Calificación (estrellas)",
            "porcentaje": "Reseñas (%)",
            "polarity": "Polaridad",
            "size": "Reseñas",
        },
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    return style_figure(figure, "Las calificaciones se concentran en 4 y 5 estrellas")


def plot_length_distribution(reviews: pd.DataFrame) -> go.Figure:
    """Histograma de longitud (escala log2) normalizado por polaridad."""
    figure = px.histogram(
        reviews,
        x="log_words",
        color="polarity",
        histnorm="percent",
        barmode="overlay",
        opacity=0.6,
        nbins=40,
        color_discrete_map=POLARITY_COLORS,
        labels={"log_words": "Palabras por reseña", "polarity": "Polaridad"},
    )
    words = np.array([1, 3, 10, 30, 100, 300, 1000])
    figure.update_xaxes(tickvals=np.log2(words + 1), ticktext=[str(w) for w in words])
    figure.update_yaxes(title_text="Reseñas de cada polaridad (%)")
    return style_figure(
        figure, "Las opiniones negativas/neutras tienden a ser más largas"
    )


def negative_rate_by_length(reviews: pd.DataFrame) -> pd.DataFrame:
    """Porcentaje de opiniones negativas por cuartil de longitud y tienda."""
    subset = reviews.loc[reviews["source"].isin(list(SOURCE_COLORS))]
    rates = (
        subset.assign(negativa=100 * (1 - subset["is_positive"]))
        .groupby(["length_group", "source"], observed=True)["negativa"]
        .agg(["mean", "size"])
        .reset_index()
    )
    return rates.assign(length_group=rates["length_group"].astype(str))


def plot_negative_rate(reviews: pd.DataFrame) -> go.Figure:
    """Relación entre longitud y opiniones negativas, separada por tienda."""
    rates = negative_rate_by_length(reviews)
    figure = px.line(
        rates,
        x="length_group",
        y="mean",
        color="source",
        markers=True,
        text=rates["mean"].map(format_percent),
        hover_data={"size": ":,", "mean": ":.2f"},
        color_discrete_map=SOURCE_COLORS,
        labels={
            "length_group": "Cuartil de longitud",
            "mean": "Opiniones negativas/neutras (%)",
            "source": "Tienda",
            "size": "Reseñas",
        },
    )
    figure.update_traces(
        line={"width": 2}, marker={"size": 9}, textposition="top center"
    )
    figure.update_yaxes(rangemode="tozero")
    return style_figure(
        figure, "A mayor longitud, más opiniones negativas en ambas tiendas"
    )


def plot_monthly_rate(reviews: pd.DataFrame, min_reviews: int = 100) -> go.Figure:
    """Evolución mensual de opiniones negativas en meses con muestra suficiente."""
    dated = reviews.dropna(subset=["review_date"])
    month = dated["review_date"].dt.tz_localize(None).dt.to_period("M")
    monthly = (
        dated.assign(
            mes=month.dt.to_timestamp(), negativa=100 * (1 - dated["is_positive"])
        )
        .groupby("mes")["negativa"]
        .agg(["mean", "size"])
        .query("size >= @min_reviews")
        .reset_index()
    )
    figure = px.line(
        monthly,
        x="mes",
        y="mean",
        markers=True,
        hover_data={"size": ":,", "mean": ":.2f"},
        color_discrete_sequence=[BLUE],
        labels={
            "mes": "Mes",
            "mean": "Opiniones negativas/neutras (%)",
            "size": "Reseñas",
        },
    )
    figure.update_traces(line={"width": 2}, marker={"size": 8})
    figure.update_yaxes(rangemode="tozero")
    return style_figure(
        figure, f"Opiniones negativas por mes (meses con ≥ {min_reviews} reseñas)"
    )


def plot_outliers(reviews: pd.DataFrame) -> Figure:
    """Longitud original, winsorizada y en escala logarítmica."""
    panels = {
        "word_count": "Original (palabras)",
        "word_count_wins": "Winsorizada (palabras)",
        "log_words": "log2(palabras + 1)",
    }
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.2), constrained_layout=True)
    for axis, (column, title) in zip(axes, panels.items(), strict=True):
        sns.boxplot(x=reviews[column], ax=axis, color=BLUE, fliersize=2, width=0.4)
        axis.set(title=title, xlabel="")
    sns.despine(figure, left=True)
    return figure


def plot_length_by_source(reviews: pd.DataFrame) -> Figure:
    """Longitud winsorizada por tienda y polaridad."""
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    sns.boxplot(
        data=reviews,
        x="source",
        y="word_count_wins",
        hue="polarity",
        order=["BestBuy", "Amazon", "Otra"],
        hue_order=[POSITIVE, NEGATIVE],
        palette=POLARITY_COLORS,
        showfliers=False,
        gap=0.1,
        ax=axis,
    )
    axis.set(
        title="Longitud de la reseña por tienda y polaridad",
        xlabel="Tienda",
        ylabel="Palabras (winsorizado)",
    )
    axis.legend(title="Polaridad", frameon=False)
    sns.despine(figure)
    return figure


def plot_null_distribution(null: npt.NDArray[np.float64], observed: float) -> go.Figure:
    """Distribución nula de la permutación frente al valor observado."""
    figure = px.histogram(
        x=null,
        nbins=50,
        color_discrete_sequence=[BLUE],
        labels={"x": "Diferencia de medias de log2(palabras + 1)"},
    )
    figure.add_vline(
        x=observed,
        line={"color": INK, "width": 2, "dash": "dash"},
        annotation_text=f"Observado: {format_decimal(observed, 2)}",
        annotation_position="top left",
    )
    figure.update_yaxes(title_text="Permutaciones")
    return style_figure(
        figure, "El valor observado queda fuera de la distribución nula"
    )


def plot_roc(
    models: dict[str, FittedModel], y_true: npt.NDArray[np.int64]
) -> go.Figure:
    """Curvas ROC de los modelos en el conjunto de prueba."""
    curves = []
    colors = {}
    for name, model in models.items():
        false_positive, true_positive, _ = roc_curve(y_true, model.test_scores)
        auc = format_decimal(float(roc_auc_score(y_true, model.test_scores)))
        label = f"{name} · AUC = {auc}"
        colors[label] = MODEL_COLORS[name]
        curves.append(
            pd.DataFrame({"fpr": false_positive, "tpr": true_positive, "modelo": label})
        )
    figure = px.line(
        pd.concat(curves, ignore_index=True),
        x="fpr",
        y="tpr",
        color="modelo",
        color_discrete_map=colors,
        render_mode="svg",
        labels={
            "fpr": "Tasa de falsos positivos",
            "tpr": "Tasa de verdaderos positivos",
            "modelo": "",
        },
    )
    figure.update_traces(line={"width": 2})
    figure.add_shape(
        type="line", x0=0, y0=0, x1=1, y1=1, line={"color": MUTED, "dash": "dot"}
    )
    return style_figure(figure, "Curva ROC en el conjunto de prueba")


def plot_confusion(
    models: dict[str, FittedModel], y_true: npt.NDArray[np.int64]
) -> Figure:
    """Matrices de confusión con recuentos y porcentaje por clase real."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for axis, (name, model) in zip(axes, models.items(), strict=True):
        counts = confusion_table(y_true, model.test_predictions)
        share = counts / counts.sum(axis=1, keepdims=True)
        labels = [
            [
                f"{format_count(count)}\n({format_percent(100 * part)})"
                for count, part in zip(*row, strict=True)
            ]
            for row in zip(counts, share, strict=True)
        ]
        sns.heatmap(
            share,
            annot=np.array(labels),
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            linewidths=2,
            xticklabels=[NEGATIVE, POSITIVE],
            yticklabels=[NEGATIVE, POSITIVE],
            ax=axis,
        )
        axis.set(title=name, xlabel="Clase predicha", ylabel="Clase real")
    return figure


def plot_confusion_interactive(
    models: dict[str, FittedModel], y_true: npt.NDArray[np.int64]
) -> go.Figure:
    """Matrices de confusión interactivas, una por modelo."""
    counts = np.stack(
        [confusion_table(y_true, model.test_predictions) for model in models.values()]
    )
    share = 100 * counts / counts.sum(axis=2, keepdims=True)
    figure = px.imshow(
        share,
        facet_col=0,
        x=[NEGATIVE, POSITIVE],
        y=[NEGATIVE, POSITIVE],
        zmin=0,
        zmax=100,
        color_continuous_scale=["#eef4fd", "#84b9f3", "#1757ac"],
        labels={"x": "Clase predicha", "y": "Clase real", "color": "% de la clase"},
    )
    for trace, title, name, count, part in zip(
        figure.data, figure.layout.annotations, models, counts, share, strict=True
    ):
        title.text = name
        trace.text = [
            [
                f"<b>{format_percent(value)}</b><br>{format_count(total)} reseñas"
                for total, value in zip(*row, strict=True)
            ]
            for row in zip(count, part, strict=True)
        ]
        trace.texttemplate = "%{text}"
        trace.hovertemplate = "Real: %{y}<br>Predicha: %{x}<br>%{text}<extra></extra>"
    styled = style_figure(figure, "Matrices de confusión en el conjunto de prueba")
    styled.update_layout(coloraxis_showscale=False)
    styled.update_traces(xgap=4, ygap=4, textfont_size=15)
    return styled


def plot_top_terms(terms: pd.DataFrame) -> go.Figure:
    """Términos que más inclinan la regresión logística hacia cada polaridad."""
    data = terms.assign(
        polaridad=np.where(terms["coeficiente"] > 0, POSITIVE, NEGATIVE)
    )
    figure = px.bar(
        data,
        x="coeficiente",
        y="término",
        color="polaridad",
        orientation="h",
        color_discrete_map=POLARITY_COLORS,
        labels={"coeficiente": "Coeficiente", "término": "", "polaridad": "Polaridad"},
    )
    figure.update_yaxes(
        categoryorder="array", categoryarray=data["término"].tolist(), dtick=1
    )
    styled = style_figure(figure, "Palabras que más pesan en la clasificación")
    styled.update_layout(height=720)
    return styled
