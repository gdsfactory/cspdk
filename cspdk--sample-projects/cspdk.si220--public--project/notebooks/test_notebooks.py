"""Run the plain Python tutorials in cell order without a Jupyter server."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

NOTEBOOKS = Path(__file__).parent


@pytest.mark.parametrize("filename", sorted(p.name for p in NOTEBOOKS.glob("*.ipynb")))
def test_tutorial(filename: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise plotting as well as the code behind each example."""
    if filename == "20_modesolver_fem.ipynb":
        pytest.importorskip("femwell")
    if filename in {"20_modesolver_fem.ipynb", "22_heater_fem.ipynb"}:
        pytest.importorskip("skfem")
    if filename == "4_circuit_optimization.ipynb":
        pytest.importorskip("ipywidgets")

    path = NOTEBOOKS / filename
    notebook = json.loads(path.read_text(encoding="utf-8"))

    def render() -> None:
        for number in plt.get_fignums():
            figure = plt.figure(number)
            figure.canvas.draw()
            plt.close(figure)

    monkeypatch.setattr(plt, "show", render)
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{filename} cell {index}", "exec"), namespace)
    render()
