"""Ensambla y ejecuta el cuaderno autocontenido de Colab.

La plantilla importa el paquete para poder verificarla con Ruff y mypy. Este script
sustituye cada celda ``# inline: modulo`` por el código de ese módulo y reúne todos
los imports en la primera celda.
"""

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Final

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT: Final = Path(__file__).resolve().parents[1]
PACKAGE: Final = "review_sentiment"
TEMPLATE: Final = ROOT / "notebooks" / "template.py"
OUTPUT: Final = ROOT / "notebooks" / "analisis_sentimientos.ipynb"
INLINE_PATTERN: Final = re.compile(r"# inline: (\w+)")
FUTURE_IMPORT: Final = "from __future__ import annotations"


def split_imports(source: str) -> tuple[set[str], str]:
    """Separa los imports externos del resto del código y omite el docstring."""
    imports: set[str] = set()
    lines = source.splitlines()
    for index, node in enumerate(ast.parse(source).body):
        is_docstring = (
            index == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
        )
        if not (is_docstring or isinstance(node, ast.Import | ast.ImportFrom)):
            continue
        if isinstance(node, ast.Import) or (
            isinstance(node, ast.ImportFrom)
            and not (node.module or "").startswith((PACKAGE, "__future__"))
        ):
            imports.add(ast.unparse(node))
        end = node.end_lineno or node.lineno
        lines[node.lineno - 1 : end] = [""] * (end - node.lineno + 1)
    return imports, "\n".join(lines).strip()


def run_ruff(source: str) -> str:
    """Ordena los imports y da formato a un fragmento de código."""
    commands = (["check", "--select", "I", "--fix", "--quiet"], ["format", "--quiet"])
    for command in commands:
        source = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "ruff",
                *command,
                "--stdin-filename",
                "cell.py",
                "-",
            ],
            input=source,
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout
    return source.strip()


def build_notebook() -> nbformat.NotebookNode:
    """Genera el cuaderno a partir de la plantilla y los módulos del paquete."""
    notebook: nbformat.NotebookNode = jupytext.read(TEMPLATE)
    imports: set[str] = set()
    for position, cell in enumerate(notebook.cells):
        cell["id"] = f"celda-{position:02d}"
        if cell.cell_type != "code":
            continue
        source = cell.source
        if match := INLINE_PATTERN.fullmatch(source.strip()):
            module = ROOT / "src" / PACKAGE / f"{match.group(1)}.py"
            source = module.read_text(encoding="utf-8")
        cell_imports, body = split_imports(source)
        imports |= cell_imports
        cell.source = run_ruff(body) if body else ""
    first_code = next(cell for cell in notebook.cells if cell.cell_type == "code")
    first_code.source = run_ruff("\n".join([FUTURE_IMPORT, *sorted(imports)]))
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "toc_visible": True},
    }
    return notebook


def sources(notebook: nbformat.NotebookNode) -> list[str]:
    """Devuelve solo el contenido de las celdas, sin sus salidas."""
    return [cell.source for cell in notebook.cells]


def main() -> int:
    """Punto de entrada de la línea de comandos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="solo comprueba que el cuaderno esté sincronizado con src/",
    )
    arguments = parser.parse_args()
    notebook = build_notebook()
    if arguments.check:
        in_sync = OUTPUT.exists() and sources(notebook) == sources(
            nbformat.read(OUTPUT, as_version=4)
        )
        print("Cuaderno sincronizado" if in_sync else "Cuaderno desactualizado")
        return 0 if in_sync else 1
    os.environ["PLOTLY_RENDERER"] = "plotly_mimetype+notebook_connected"
    NotebookClient(
        notebook,
        timeout=1_800,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    nbformat.write(notebook, OUTPUT)
    print(f"Cuaderno generado: {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
