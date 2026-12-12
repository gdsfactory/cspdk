"""Geometry and optional FEM checks for the exploratory Si500 gap sweep."""

import numpy as np
import pytest
import shapely as sh

from cspdk.si500 import PDK, cells
from scripts.si500_coupler import (
    GAPS,
    SEPARATIONS,
    WAVELENGTH,
    WIDTH,
    cross_power,
    splitting,
)


@pytest.mark.parametrize("gap", GAPS)
def test_both_approaches(gap):
    """Compare the nominal integral with independent slices of both drawn ribs."""
    PDK.activate()
    c = cells.coupler(gap=gap)
    ribs = c.get_polygons_points(by="name", layers=("WG",))["WG"]
    x = np.linspace(c.ports["o1"].dx, c.ports["o3"].dx, 501)
    cuts = sh.linestrings(np.column_stack([x, x]), np.tile([-5, 5], (len(x), 1)))
    y1, y2 = [
        sh.get_y(sh.centroid(sh.intersection(sh.Polygon(points), cuts)))
        for points in ribs
    ]
    ds = np.hypot(np.diff(x), np.diff(y1))
    assert ds.sum() == pytest.approx(c.info["path_length"], abs=0.002)

    # Synthetic exponential splitting isolates the geometry from the FEM solver.
    local_gap = np.abs(y1 - y2) - WIDTH
    dn = 0.1 * np.exp(-4.5 * local_gap)
    integral = 0.5 * (dn[1:] + dn[:-1]) @ ds
    expected = np.sin(np.pi * integral / WAVELENGTH) ** 2
    actual = cross_power(gap, 0.1 * np.exp(-4.5 * np.array(SEPARATIONS)))
    assert actual == pytest.approx(expected, abs=0.001)


def test_nominal_supermodes():
    """The TE splitting converges under mesh refinement at the default gap."""
    pytest.importorskip("femwell")
    coarse = splitting(0.236, step=0.05)
    fine = splitting(0.236, step=0.03)
    assert coarse == pytest.approx(fine, rel=0.003)
    assert fine == pytest.approx(0.04424, abs=0.0001)
