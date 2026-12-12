"""Run the SiN300 layout examples without launching KLayout or a plot window."""

import runpy
from inspect import signature

import gdsfactory as gf
import matplotlib.pyplot as plt
import numpy as np
import pytest


@pytest.mark.parametrize(
    "script, outputs",
    [
        ("all_cells2", 0),
        ("get_route_nc", 0),
        ("circuit_simulations_nc", 2),
        ("circuit_simulations_nc_with_routing", 3),
    ],
)
def test_layout_example(script, outputs, monkeypatch):
    """Check the displayed layout for routing errors and every trace for interference."""
    layouts = []
    monkeypatch.setattr(gf.Component, "show", lambda self: layouts.append(self))
    monkeypatch.setattr(plt, "show", lambda: None)
    result = runpy.run_module(f"cspdk.sin300.samples.{script}", run_name="__main__")
    (chip,) = layouts
    assert chip.dxsize > 0
    assert chip.get_region((1000, 0)).is_empty()
    if outputs:
        plt.close(result["fig"])
        power = np.array([line.get_ydata() for line in result["ax"].lines])
        assert len(power) == outputs
        assert np.all(np.ptp(power, axis=1) > 0.3)
        assert np.all(power.sum(axis=0) <= 1)


@pytest.mark.parametrize("band", ["nc", "no"])
def test_indices_match_mode_solver(band):
    """Compare a coarse solve against the registered fine-mesh defaults."""
    pytest.importorskip("femwell")
    from cspdk.sin300 import models
    from cspdk.sin300.samples.mode_solver_n import indices
    from cspdk.sin300.tech import Tech

    params = signature(getattr(models, f"straight_{band}")).parameters
    width = getattr(Tech, f"width_{band}")
    actual = indices(width, params["wl0"].default, step=0.05)
    expected = params["neff"].default, params["ng"].default
    assert actual == pytest.approx(expected, abs=6e-5)
