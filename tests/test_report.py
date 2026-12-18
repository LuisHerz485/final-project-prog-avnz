"""Pruebas del informe HTML."""

from pathlib import Path

import plotly.graph_objects as go

from review_sentiment.plots import format_count, format_decimal, format_percent
from review_sentiment.report import CHART_COPY, ChartSection, export_report


def test_spanish_number_formats() -> None:
    assert format_percent(8.14) == "8,1 %"
    assert format_count(48076) == "48.076"
    assert format_decimal(0.9089) == "0,909"


def test_report_writes_linked_offline_pages(tmp_path: Path) -> None:
    figure = go.Figure(go.Bar(x=[1], y=[2]), layout={"title": "Original"})
    sections = [ChartSection(slug, figure, {"<Dato>": "1"}) for slug in CHART_COPY]
    index = export_report(sections, {"Total": "8"}, tmp_path).read_text("utf-8")
    assert (tmp_path / "plotly.min.js").stat().st_size > 1_000_000
    assert "&lt;Dato&gt;" in index
    for slug in CHART_COPY:
        assert f'href="#{slug}"' in index
        assert (tmp_path / f"{slug}.html").exists()
    assert figure.layout.title.text == "Original"
