"""Convert the published docs notebooks to Markdown pages.

The notebooks are stored without outputs and are published as code walkthroughs:
the Meep notebooks run simulations on GDSFactory+, which needs an API key the docs
build doesn't have. thermal_mzi_analysis is an internal model investigation that
predates the current heater model, so it is not published.

Usage: python .github/write_notebooks.py
"""

import sys
from pathlib import Path

import nbformat
from nbconvert import MarkdownExporter

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO / "docs" / "notebooks"
SI220 = REPO / "cspdk--sample-projects" / "cspdk.si220--public--project" / "notebooks"
GITHUB = "https://github.com/gdsfactory/cspdk"
PUBLISHED = [NOTEBOOKS / "meep_dc.ipynb", NOTEBOOKS / "meep_mmi.ipynb"]
PUBLISHED.extend(sorted(SI220.glob("*.ipynb")))

sys.path.insert(0, str(REPO / "docs"))
from hooks import process  # noqa: E402

exporter = MarkdownExporter()
for source in PUBLISHED:
    notebook = nbformat.read(source, as_version=4)
    body, _ = exporter.from_notebook_node(notebook)
    if source.parent == SI220:
        # The exercise links are relative to the notebook directory in both formats.
        for sibling in PUBLISHED:
            body = body.replace(f"]({sibling.name})", f"]({sibling.stem}.md)")
        project = SI220.parent.relative_to(REPO).as_posix()
        heading, rest = body.split("\n", 1)
        body = (
            f"{heading}\n\n[Open the notebook]({GITHUB}/blob/main/{project}/notebooks/{source.name})"
            f" · [Set up the Si220 project]({GITHUB}/tree/main/{project}#si220-tutorials)\n{rest}"
        )
    page = NOTEBOOKS / f"{source.stem}.md"
    page.write_text(process(body), encoding="utf-8")
    print(f"Wrote {page}")
