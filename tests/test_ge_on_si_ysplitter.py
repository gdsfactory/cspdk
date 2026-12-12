"""Geometry and simulation regressions for the experimental Ge Y."""

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import pytest
import sax

from cspdk.ge_on_si import PDK, cells, models, tech
from cspdk.ge_on_si._ysplitter import GAPS, TAPER_LENGTHS
from scripts.ge_on_si_ysplitter import simulate


@pytest.fixture(autouse=True)
def activate_pdk():
    """Build in the Ge-on-Si PDK."""
    PDK.activate()


@pytest.mark.parametrize("gap", GAPS)
@pytest.mark.parametrize("length", TAPER_LENGTHS)
def test_splitter_mask(length, gap):
    """The notch opens symmetrically and meets the MPW #7 minimum gap."""
    c = cells.ysplitter(taper_length=length, gap=gap)
    rib = c.get_region("WG").merged()
    assert rib.count() == 1
    assert (rib ^ rib.transformed(kdb.Trans.M0)).is_empty()
    assert rib.space_check(c.kcl.to_dbu(0.7)).is_empty()
    assert c.info["min_bend_radius"] >= tech.TECH.radius_rib
    assert c.ports["o2"].dcenter == (length + 120, 8)
    assert c.ports["o3"].dcenter == (length + 120, -8)
    x = c.kcl.to_dbu(length)
    notch = rib & kdb.Region(kdb.Box(x, rib.bbox().bottom, x + 1, rib.bbox().top))
    lower, upper = sorted((p.bbox() for p in notch.each()), key=lambda box: box.bottom)
    assert upper.bottom - lower.top == c.kcl.to_dbu(gap)


@pytest.mark.parametrize("settings", [{"gap": 0.69}, {"taper_length": 51}])
def test_splitter_outside_sweep(settings):
    """No extrapolation past the simulated range."""
    with pytest.raises(ValueError, match=next(iter(settings))):
        cells.ysplitter(**settings)
    assert np.isnan(models.ysplitter(**settings)["o1", "o2"])


@pytest.mark.parametrize(
    "wl,length,gap",
    [
        (3.68, 50, 0.7),
        (3.71, 35, 0.85),
        (3.8, 40, 0.8),
        (3.89, 40, 0.8),
        (3.92, 30, 1.0),
    ],
)
def test_splitter_transmission(wl, length, gap):
    """Compare both complex port amplitudes with an independent coarser mesh."""
    arms = simulate(length, gap, dx=0.1, dy=0.05, wl=wl)
    s = models.ysplitter(wl=wl, taper_length=length, gap=gap, loss=0)
    reference = models.straight(wl=wl, length=length + 120, loss=0)["o1", "o2"]
    np.testing.assert_allclose(
        [s["o1", p] / reference for p in ("o2", "o3")], arms, atol=0.002
    )


def test_splitter_circuit():
    """A non-default flare and gap propagate through the layout netlist."""
    c = gf.Component()
    settings = {"gap": 0.75, "taper_length": 35}
    y = c << cells.ysplitter(**settings)
    for port in y.ports:
        extension = c << cells.straight(length=100)
        extension.connect("o1", port)
        c.add_port(port.name, port=extension.ports["o2"])
    circuit, _ = sax.circuit(c.get_netlist(on_dangling_port="error"), models=PDK.models)
    wl = np.array([3.79, 3.80, 3.81])
    through = models.straight(wl=wl, length=200)["o1", "o2"]
    expected = models.ysplitter(wl=wl, **settings)["o1", "o2"] * through
    for port in ("o2", "o3"):
        np.testing.assert_allclose(circuit(wl=wl)["o1", port], expected)
