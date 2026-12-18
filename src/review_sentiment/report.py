"""Informe HTML interactivo: una página por gráfico y un panel que los reúne."""

from dataclasses import dataclass
from html import escape
from pathlib import Path
from string import Template
from typing import Final

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs, get_plotlyjs_version

Highlights = dict[str, str]

REPORT_TITLE: Final = "¿Qué dice una reseña que no dicen sus estrellas?"
REPORT_LEAD: Final = (
    "Análisis de sentimientos y valoración en reseñas de productos de Amazon. "
    "Pasa el cursor sobre cualquier gráfico para ver los valores exactos."
)
PLOTLY_FILE: Final = "plotly.min.js"
INDEX_FILE: Final = "index.html"


@dataclass(frozen=True, slots=True)
class ChartCopy:
    """Textos que acompañan a un gráfico."""

    short_name: str
    title: str
    takeaway: str
    how_to_read: str


@dataclass(frozen=True, slots=True)
class ChartSection:
    """Gráfico listo para publicarse, con sus cifras destacadas."""

    slug: str
    figure: go.Figure
    highlights: Highlights


CHART_COPY: Final[dict[str, ChartCopy]] = {
    "01_calificaciones": ChartCopy(
        "Calificaciones",
        "Casi todas las opiniones son positivas",
        "Las reseñas de 4 y 5 estrellas dominan la muestra. Con tanto desbalance, "
        "acertar mucho no significa detectar a los clientes descontentos.",
        "Cada barra es el porcentaje de reseñas con esa calificación. El color "
        "separa las positivas de las negativas o neutras.",
    ),
    "02_longitud_polaridad": ChartCopy(
        "Longitud",
        "Quien está descontento escribe más",
        "La distribución de las opiniones negativas o neutras está desplazada hacia "
        "los textos largos, aunque ambas se superponen bastante.",
        "Cada color suma 100 % por separado. El eje horizontal es logarítmico: cada "
        "paso multiplica el número de palabras.",
    ),
    "03_evolucion_mensual": ChartCopy(
        "Evolución",
        "La insatisfacción varía, pero no desaparece",
        "El porcentaje de opiniones negativas o neutras oscila de un mes a otro sin "
        "una tendencia clara.",
        "Cada punto es un mes. Solo se muestran los que tienen al menos 100 reseñas, "
        "para evitar porcentajes inestables.",
    ),
    "04_negativas_por_longitud": ChartCopy(
        "Longitud y tienda",
        "A más palabras, más críticas en ambas tiendas",
        "El patrón se repite en Amazon y en BestBuy, pero es mucho más marcado en "
        "Amazon. Por eso el análisis controla la tienda de origen.",
        "Cada punto es el porcentaje de opiniones negativas o neutras en ese cuartil "
        "de longitud, de las reseñas más cortas a las más largas.",
    ),
    "05_permutacion": ChartCopy(
        "Permutación",
        "La diferencia no se explica por azar",
        "Al mezclar las etiquetas miles de veces dentro de cada tienda, nunca aparece "
        "una diferencia tan grande como la observada.",
        "Las barras muestran las diferencias que produce el azar. La línea "
        "discontinua es la diferencia real.",
    ),
    "06_curva_roc": ChartCopy(
        "Curva ROC",
        "Los dos modelos distinguen bien las opiniones",
        "La regresión logística supera a Naive Bayes por un margen pequeño. Ambos "
        "quedan muy por encima de una clasificación al azar.",
        "Cuanto más se acerca la curva a la esquina superior izquierda, mejor es el "
        "modelo. La línea de puntos equivale a lanzar una moneda.",
    ),
    "07_terminos": ChartCopy(
        "Palabras",
        "Las palabras que inclinan la balanza",
        "El modelo aprendió señales que una persona reconocería: quejas y "
        "devoluciones a un lado, entusiasmo y facilidad de uso al otro.",
        "La longitud de la barra es el peso del término en la regresión logística. "
        "Hacia la izquierda resta y hacia la derecha suma positividad.",
    ),
    "08_matrices_confusion": ChartCopy(
        "Aciertos y errores",
        "Detectar a los descontentos es lo difícil",
        "Los modelos reconocen casi todas las opiniones positivas, pero dejan pasar "
        "una parte importante de las negativas o neutras.",
        "Cada fila es la opinión real y suma 100 %. La diagonal, de arriba a la "
        "izquierda a abajo a la derecha, son los aciertos.",
    ),
}

STYLE: Final = """
:root { color-scheme: light; --ink: #14213d; --text: #2b3650; --muted: #5b6780;
  --page: #f3f6fb; --card: #ffffff; --line: #dfe5f0; --blue: #1f69c1;
  --orange: #f47230; }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 76px; }
body { margin: 0; background: var(--page); color: var(--text); line-height: 1.55;
  font-family: "Avenir Next", "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
a { color: var(--blue); }
a:focus-visible { outline: 3px solid var(--orange); outline-offset: 3px; }
.wrap { width: min(1120px, 100% - 40px); margin-inline: auto; }
header { background: var(--ink); color: #fff; padding: 56px 0 60px; }
header h1 { font-size: clamp(1.9rem, 4.6vw, 3.2rem); line-height: 1.1; margin: 0;
  max-width: 19ch; letter-spacing: -0.02em; text-wrap: balance; }
header p { color: #c9d4ea; font-size: 1.08rem; max-width: 62ch; margin: 18px 0 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 28px; margin: 40px 0 0; }
.kpis dd { margin: 0; font-size: 2.1rem; font-weight: 700; color: #fff;
  font-variant-numeric: tabular-nums; }
.kpis dt { color: #c9d4ea; font-size: 0.95rem; }
.kpis div { display: flex; flex-direction: column-reverse; justify-content: end; }
nav { position: sticky; top: 0; z-index: 10; background: #fff;
  border-bottom: 1px solid var(--line); }
nav .wrap { display: flex; gap: 6px; overflow-x: auto; padding-block: 10px; }
nav a { color: var(--ink); text-decoration: none; white-space: nowrap;
  padding: 7px 13px; border-radius: 999px; font-size: 0.93rem; font-weight: 500; }
nav a:hover { background: var(--page); }
nav a[aria-current] { background: var(--ink); color: #fff; }
main { padding-block: 44px 64px; display: grid; gap: 40px; }
section { background: var(--card); border-radius: 18px; padding: 34px;
  box-shadow: 0 1px 2px rgb(20 33 61 / 6%), 0 10px 30px rgb(20 33 61 / 6%); }
section h2 { color: var(--ink); font-size: clamp(1.4rem, 2.8vw, 1.95rem);
  line-height: 1.2; margin: 0 0 10px; letter-spacing: -0.01em; }
section > p { max-width: 70ch; margin: 0; font-size: 1.05rem; }
.facts { display: flex; flex-wrap: wrap; gap: 12px 40px; margin: 24px 0 8px; }
section > .facts:first-child { margin-top: 0; }
.facts div { display: flex; flex-direction: column-reverse; }
.facts dd { margin: 0; color: var(--ink); font-size: 1.55rem; font-weight: 700;
  font-variant-numeric: tabular-nums; }
.facts dt { color: var(--muted); font-size: 0.9rem; }
.chart { margin-top: 12px; min-width: 0; overflow-x: auto; }
.chart > div { min-width: 600px; }
.reading { background: var(--page); border-radius: 12px; padding: 14px 18px;
  margin-top: 16px; font-size: 0.97rem; }
.reading strong { color: var(--ink); }
.pager { display: flex; justify-content: space-between; gap: 16px; }
footer { color: var(--muted); font-size: 0.9rem; padding-bottom: 48px; }
@media (max-width: 640px) { section { padding: 22px 16px; border-radius: 14px; }
  header { padding: 36px 0 40px; } }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
@media print { nav, .pager { display: none; } section { break-inside: avoid; } }
"""

# Usa la copia local de Plotly y recurre a internet solo si falta.
PAGE: Final = Template("""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$page_title</title>
<style>$style</style>
<script src="$plotly_file"></script>
<script>window.Plotly || document.write(
'<script src="https://cdn.plot.ly/plotly-$plotly_version.min.js"><\\/script>')</script>
</head>
<body>
<header><div class="wrap">$header</div></header>
<nav aria-label="Gráficos"><div class="wrap">$navigation</div></nav>
<main class="wrap">$content</main>
<footer class="wrap">Universidad Nacional del Callao · Programación, Estadística y
Analítica de Datos · Grupo 4. Datos: Datafiniti, Kaggle (CC BY-NC-SA 4.0).</footer>
</body>
</html>
""")


def render_facts(facts: Highlights, css_class: str) -> str:
    """Convierte pares etiqueta-valor en una lista de cifras destacadas."""
    items = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
        for label, value in facts.items()
    )
    return f'<dl class="{css_class}">{items}</dl>' if facts else ""


def render_section(section: ChartSection, *, show_title: bool) -> str:
    """Genera el bloque HTML de un gráfico con su explicación."""
    copy = CHART_COPY[section.slug]
    # El título va en la página: se quita del gráfico para no repetirlo.
    figure = go.Figure(section.figure)
    figure.update_layout(title=None, margin={"t": 56, "r": 24}, autosize=True)
    chart = figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=f"grafico-{section.slug}",
        config={"responsive": True, "displaylogo": False},
    )
    heading = f"<h2>{escape(copy.title)}</h2>" if show_title else ""
    intro = f"<p>{escape(copy.takeaway)}</p>" if show_title else ""
    return (
        f'<section id="{section.slug}">{heading}{intro}'
        f"{render_facts(section.highlights, 'facts')}"
        f'<div class="chart">{chart}</div>'
        f'<div class="reading"><strong>Cómo leerlo.</strong> '
        f"{escape(copy.how_to_read)}</div></section>"
    )


def render_header(heading: str, lead: str) -> str:
    """Genera el título y la entradilla de una página."""
    return f"<h1>{escape(heading)}</h1><p>{escape(lead)}</p>"


def write_page(
    path: Path, title: str, header: str, navigation: str, content: str
) -> None:
    """Escribe una página completa con el estilo común."""
    path.write_text(
        PAGE.substitute(
            page_title=escape(title),
            style=STYLE,
            plotly_file=PLOTLY_FILE,
            plotly_version=get_plotlyjs_version(),
            header=header,
            navigation=navigation,
            content=content,
        ),
        encoding="utf-8",
    )


def render_pager(slugs: list[str], position: int) -> str:
    """Enlaces al gráfico anterior y al siguiente."""
    links = ["<span></span>", "<span></span>"]
    if position > 0:
        slug = slugs[position - 1]
        links[0] = f'<a href="{slug}.html">← {escape(CHART_COPY[slug].short_name)}</a>'
    if position < len(slugs) - 1:
        slug = slugs[position + 1]
        links[1] = f'<a href="{slug}.html">{escape(CHART_COPY[slug].short_name)} →</a>'
    return f'<div class="pager">{"".join(links)}</div>'


def export_report(
    sections: list[ChartSection], kpis: Highlights, directory: Path
) -> Path:
    """Publica el panel general y una página por gráfico.

    Args:
        sections: Gráficos en el orden en que deben leerse.
        kpis: Cifras principales que encabezan el panel.
        directory: Carpeta de destino.

    Returns:
        Ruta del panel general.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / PLOTLY_FILE).write_text(get_plotlyjs(), encoding="utf-8")
    slugs = [section.slug for section in sections]
    for position, section in enumerate(sections):
        copy = CHART_COPY[section.slug]
        current = {section.slug: ' aria-current="page"'}
        links = "".join(
            f'<a href="{slug}.html"{current.get(slug, "")}>'
            f"{escape(CHART_COPY[slug].short_name)}</a>"
            for slug in slugs
        )
        write_page(
            directory / f"{section.slug}.html",
            copy.title,
            render_header(copy.title, copy.takeaway),
            f'<a href="{INDEX_FILE}">Panel completo</a>{links}',
            render_section(section, show_title=False) + render_pager(slugs, position),
        )
    index_path = directory / INDEX_FILE
    write_page(
        index_path,
        REPORT_TITLE,
        render_header(REPORT_TITLE, REPORT_LEAD) + render_facts(kpis, "kpis"),
        "".join(
            f'<a href="#{slug}">{escape(CHART_COPY[slug].short_name)}</a>'
            for slug in slugs
        ),
        "".join(render_section(section, show_title=True) for section in sections),
    )
    return index_path
