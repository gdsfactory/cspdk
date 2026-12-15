"""Guard against misleading scales and missing paths in the model gallery."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from matplotlib.figure import Figure

response = run_path(str(Path(__file__).parents[1] / ".github/write_models.py"))[
    "_response"
]
WL_NM = np.linspace(1500, 1600, 101)


def test_relative_phase():
    """A lossless delay changes phase, even though power stays at 0 dB."""
    cycles = (WL_NM - 1550) / 10
    field = np.exp(2j * np.pi * cycles)
    ax = Figure().subplots()
    response(ax, WL_NM, {("o1", "o2"): field})
    assert "100%  (0 dB)" in ax.get_title()
    assert "cycles" in ax.get_ylabel()
    np.testing.assert_allclose(ax.lines[0].get_ydata(), cycles, atol=1e-12)


def test_constant_split():
    """Display each output as a fraction of incident power."""
    ax = Figure().subplots()
    response(ax, WL_NM, {("o1", "o2"): 0.5, ("o1", "o3"): 0.5j})
    assert [bar.get_width() for bar in ax.patches] == [25, 25]
    assert all(
        "25%" in text.get_text() and "-6.021 dB" in text.get_text() for text in ax.texts
    )


def test_weak_spectrum():
    """Keep low power measurable and label both paths on a shared curve."""
    field = np.linspace(1e-7, 1e-6, WL_NM.size)
    ax = Figure().subplots()
    response(ax, WL_NM, {("o1", "o2"): field, ("o1", "o3"): 1j * field})
    (line,) = ax.lines
    assert "o2" in line.get_label() and "o3" in line.get_label()
    np.testing.assert_allclose(line.get_ydata(), 20 * np.log10(field))


def test_nonfinite_spectrum():
    """Fail the documentation build on a broken model."""
    with pytest.raises(ValueError, match="Non-finite"):
        response(Figure().subplots(), WL_NM, {("o1", "o2"): np.nan})
