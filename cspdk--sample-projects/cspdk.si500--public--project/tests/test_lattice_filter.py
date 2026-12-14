"""Verify mask connectivity, model geometry and fibre-to-fibre spectra."""

import csv

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.si500 import LAYER, PDK

from mycspdk.__main__ import main
from mycspdk.samples.lattice_filter import HAS_GAP_MODEL, lattice_filter, transmission


def test_lattice_layout():
    """Read back the rounded gaps and check both physical paths on the mask."""
    PDK.activate()
    chip = lattice_filter(gap=0.3296, outer_length=3, middle_length=10)
    for side in ("W", "E"):
        lower, upper = chip.ports[f"{side}1"], chip.ports[f"{side}2"]
        assert upper.dx == lower.dx
        assert upper.dy - lower.dy == pytest.approx(127)
    wg = chip.get_region(LAYER.WG).merged()
    assert wg.space_check(chip.kcl.to_dbu(0.2)).is_empty()
    paths = [
        sorted(p.name for p in chip.ports if poly.inside(kdb.Point(*p.icenter)))
        for poly in wg.each()
    ]
    assert sorted(paths) == [["E1", "W1"], ["E2", "W2"]]
    instances = chip.get_netlist(on_dangling_port="error")["instances"]
    for name, length in (("dc1", 3), ("dc2", 10), ("dc3", 3)):
        dc = chip.insts[name]
        x = (dc.ports["o1"].ix + dc.ports["o4"].ix) // 2
        cut = wg & kdb.Region(kdb.Box(x - 1, wg.bbox().bottom, x + 1, wg.bbox().top))
        lower, upper = sorted((p.bbox() for p in cut.each()), key=lambda b: b.bottom)
        assert chip.kcl.to_um(upper.bottom - lower.top) == pytest.approx(0.330)
        assert instances[name]["settings"]["gap"] == pytest.approx(0.330)
        assert instances[name]["settings"]["length"] == length


def test_lattice_export(tmp_path):
    """Check all three gap variants against power conservation and expected fringes."""
    if not HAS_GAP_MODEL:
        with pytest.raises(RuntimeError, match="CSPDK checkout"):
            main(tmp_path, lattice=True)
        return
    main(tmp_path, lattice=True)
    assert (tmp_path / "lattice_filter.gds").stat().st_size
    assert (tmp_path / "lattice_spectra.png").stat().st_size
    with (tmp_path / "lattice_filter.csv").open(newline="") as stream:
        fibres = list(csv.DictReader(stream))
    assert {row["port"] for row in fibres} == {"W1", "W2", "E1", "E2"}
    assert all(row["type"] == "vertical_te" for row in fibres)

    data = np.loadtxt(tmp_path / "lattice_spectra.csv", delimiter=",", skiprows=1)
    assert np.all(np.isfinite(data))
    assert set(data[:, 0]) == {330, 350, 370}
    for gap in (330, 350, 370):
        _, wl, through, cross = data[data[:, 0] == gap].T
        # Lossless arms, two gratings and three 0.3 dB coupler losses.
        gc = PDK.models["grating_coupler_rectangular"](wl=wl / 1000)
        expected = np.abs(np.asarray(gc["o1", "o2"])) ** 4 * 10 ** (-0.9 / 10)
        np.testing.assert_allclose(through + cross, expected, rtol=1e-5)
        share = through / (through + cross)
        centre = share[wl == 1550].item()
        if gap == 350:
            assert centre < 1e-4
            assert share.max() > 0.999
            dips = wl[
                (share < np.roll(share, 1))
                & (share < np.roll(share, -1))
                & (share < 0.01)
            ]
            np.testing.assert_allclose(np.diff(dips), [9.55, 9.55], atol=0.15)
        else:
            assert 0.01 < centre < 0.04


@pytest.mark.skipif(
    not HAS_GAP_MODEL,
    reason="The lattice sweep requires a geometry-dependent coupler model.",
)
def test_delay_changes_output():
    """Increasing the vertical legs switches the dominant port at 1550 nm."""
    PDK.activate()
    power = transmission(lattice_filter(leg_length=6.86), np.array([1550.0]))
    assert power["E1"].item() > 100 * power["E2"].item()


@pytest.mark.parametrize(
    "settings", [{"gap": 0.401}, {"leg_length": 0}, {"middle_length": -1}]
)
def test_invalid_dimensions(settings):
    PDK.activate()
    with pytest.raises(ValueError):
        lattice_filter(**settings)
