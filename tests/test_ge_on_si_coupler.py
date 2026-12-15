"""Mask, phase, passivity and netlist checks for the experimental Ge coupler."""

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import pytest
import sax

from cspdk.ge_on_si import PDK, cells, models, tech
from scripts.ge_on_si_coupler import section, simulate


@pytest.fixture(autouse=True)
def activate_pdk():
    """Use the Ge rib cross-section and layer map."""
    PDK.activate()


@pytest.mark.parametrize("gap", [0.7, 0.8, 0.9, 1.0])
def test_fanout_matches_simulated_slice(gap):
    """Both devices retain the BPM width in y where the slope is largest."""
    for cell in (cells.coupler(gap=gap), cells.ysplitter(gap=gap)):
        # The last 120 µm of both layouts use the same outgoing fan.
        x = cell.kcl.to_dbu(cell.dxmax - 60)
        wg = cell.get_region("WG")
        window = kdb.Region(kdb.Box(x, wg.bbox().bottom, x + 1, wg.bbox().top))
        ribs = wg & window
        expected = kdb.Region()
        for width, center in section(0.5, gap):
            bottom = cell.kcl.to_dbu(center - width / 2)
            top = cell.kcl.to_dbu(center + width / 2)
            expected.insert(kdb.Box(x, bottom, x + 1, top))
        assert (ribs ^ expected).is_empty()


@pytest.mark.parametrize("length", [60, 110, 155, 210])
@pytest.mark.parametrize("gap", [0.7, 0.8, 0.9, 1.0])
def test_coupler_ribs(length, gap):
    """The two continuous ribs meet the gap over the entire parallel section."""
    c = cells.coupler(length=length, gap=gap)
    end = length + 240
    wg = c.get_region("WG", merge=True)
    assert wg.count() == 2
    assert (wg ^ wg.transformed(kdb.Trans.M0)).is_empty()
    mirror = kdb.Trans(kdb.Trans.M90, c.kcl.to_dbu(end), 0)
    assert (wg ^ wg.transformed(mirror)).is_empty()
    assert wg.space_check(c.kcl.to_dbu(0.7)).is_empty()
    assert c.info["min_bend_radius"] >= tech.TECH.radius_rib
    box = kdb.DBox(120, -10, 120 + length, 10)
    parallel = wg & kdb.Region(box.to_itype(c.kcl.dbu))
    upper = kdb.DBox(120, gap / 2, 120 + length, gap / 2 + 3.2)
    rib = kdb.Region(upper.to_itype(c.kcl.dbu))
    assert (parallel ^ (rib + rib.transformed(kdb.Trans.M0))).is_empty()
    assert [p.dcenter for p in c.ports] == [(0, -8), (0, 8), (end, 8), (end, -8)]


@pytest.mark.parametrize(
    "wl,length,gap",
    [
        (3.68, 210, 0.7),
        (3.71, 140, 0.85),
        (3.8, 155, 1.0),
        (3.8, 60, 0.7),
        (3.8, 140, 0.85),
        (3.89, 155, 1.0),
        (3.92, 155, 1.0),
    ],
)
def test_coupler_against_beam_propagation(wl, length, gap):
    """Compare complex outputs against full propagation on a coarser mesh."""
    direct = simulate(length, gap, dx=0.1, dy=0.05, wl=wl)
    reference = models.straight(wl=wl, length=length + 240, loss=0)["o1", "o2"]
    s = models.coupler(wl=wl, length=length, gap=gap, loss=0)
    amplitudes = np.array([s["o1", "o4"], s["o1", "o3"]]) / reference
    np.testing.assert_allclose(amplitudes, direct, atol=0.006)


def test_coupler_reciprocal_and_passive():
    """Both coherent input eigenstates stay passive, even between sampled gaps."""
    length = np.arange(60, 211)[:, None, None]
    gap = np.linspace(0.7, 1.0, 31)[None, :, None]
    wl = np.linspace(3.68, 3.92, 9)
    s = models.coupler(wl=wl, length=length, gap=gap, loss=0)
    for (a, b), transmission in s.items():
        np.testing.assert_array_equal(s[b, a], transmission)
    through, cross = s["o1", "o4"], s["o1", "o3"]
    np.testing.assert_array_equal(through, s["o2", "o3"])
    np.testing.assert_array_equal(cross, s["o2", "o4"])
    assert np.all(abs(through + cross) <= 1)
    assert np.all(abs(through - cross) <= 1)

    default = models.coupler()
    power = abs(default["o1", "o3"]) ** 2
    total = power + abs(default["o1", "o4"]) ** 2
    assert total == pytest.approx(0.879994, abs=1e-5)
    assert power / total == pytest.approx(0.498145, abs=1e-5)


@pytest.mark.parametrize(
    "settings", [{"gap": 0.69}, {"gap": 1.1}, {"length": 59}, {"length": 211}]
)
def test_coupler_limits(settings):
    """The layout and model reject extrapolation."""
    with pytest.raises(ValueError, match=next(iter(settings))):
        cells.coupler(**settings)
    assert np.isnan(models.coupler(**settings)["o1", "o4"])


def test_coupler_circuit():
    """Variant parameters survive netlisting and use the public model name."""
    c = gf.Component()
    settings = {"length": 125, "gap": 0.85}
    ref = c << cells.coupler(**settings)
    c.add_ports(ref.ports)
    netlist = c.get_netlist(on_dangling_port="error")
    (device,) = netlist["instances"].values()
    assert device["component"] == "coupler"
    assert device["settings"] == settings
    circuit, _ = sax.circuit(netlist, models=PDK.models)
    wl = np.array([3.79, 3.8, 3.81])
    expected = models.coupler(wl=wl, **settings)
    actual = circuit(wl=wl)
    for pair, transmission in expected.items():
        np.testing.assert_allclose(actual[pair], transmission)
