"""Tests for the e-beam event sample: the die design and the ring simulation."""

from __future__ import annotations

from pathlib import Path

import klayout.db as kdb
import numpy as np
import pytest
from cspdk.si220_ebeam_event import PDK, TECH, check
from cspdk.si220_ebeam_event.tech import LAYER

from mycspdk.__main__ import main
from mycspdk.samples.ring_die import ring_die


@pytest.fixture(autouse=True)
def activate_pdk() -> None:
    """Activate the PDK."""
    PDK.activate()


@pytest.mark.parametrize(
    ("setting", "value"), [("trench_width", 5.0), ("max_exposure_area", 2_000_000)]
)
def test_reject_old_rules(tmp_path, monkeypatch, setting, value):
    """Either October setting must prevent an export for the December dry run."""
    monkeypatch.setattr(TECH, setting, value)
    with pytest.raises(RuntimeError, match="December dry run"):
        main(tmp_path)
    assert not list(tmp_path.iterdir())


def test_ring_die_passes_event_rules() -> None:
    """The ring die fills the 6 x 3 mm design area, routes and passes DRC."""
    assert TECH.trench_width == 3.0
    assert TECH.max_exposure_area == 1_500_000
    design = ring_die()
    assert (design.xsize, design.ysize) == pytest.approx(TECH.die_size)
    assert design.get_region(LAYER.routing_error_marker, merge=True).is_empty()
    assert check(design) == []


@pytest.mark.parametrize("gap,radius", [(0.2, 124.05), (0.25, 124.025), (0.3, 124.0)])
def test_ring_loopback_clearance(gap, radius):
    """Allow exactly 200 nm of edge clearance, and reject tighter spacing."""
    wg = ring_die(gap=gap, radius=radius).get_region(LAYER.WG, merge=True)
    assert sum(polygon.holes() for polygon in wg.each()) == 1
    with pytest.raises(ValueError, match="loopback"):
        ring_die(gap=gap, radius=radius + 0.001)


def test_ring_loopback_collision():
    """The ring cannot cross the straight reference on the next row."""
    with pytest.raises(ValueError, match="loopback"):
        ring_die(radius=150)


@pytest.fixture(scope="module")
def export(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the example once and inspect both output files."""
    output = tmp_path_factory.mktemp("ring")
    main(output)
    return output


def test_headless_export(export: Path) -> None:
    """Keep the original drawn layers separate from the merged exposure."""
    layout = kdb.Layout()
    layout.read(str(export / "ring_die.gds"))
    layers = (LAYER.WG, LAYER.GRA, LAYER.FLOORPLAN)
    assert {(info.layer, info.datatype) for info in layout.layer_infos()} == set(
        map(tuple, layers)
    )
    chip = ring_die()
    assert layout.dbu == chip.kcl.dbu
    for layer in layers:
        index = layout.find_layer(*layer)
        drawn = kdb.Region(layout.top_cell().begin_shapes_rec(index))
        assert (drawn ^ chip.get_region(layer)).is_empty()


def test_ring_fsr_follows_group_index(export: Path) -> None:
    """The free spectral range is wl^2 / (ng L) with the event's ng of 3.85."""
    radius = 25.0
    sweep = np.genfromtxt(export / "ring_transmission.csv", delimiter=",", names=True)
    wl = sweep["wavelength_nm"] / 1000
    t = sweep["through_power"]
    np.testing.assert_allclose(wl, np.linspace(1.54, 1.56, 2001))
    assert np.all((0 <= t) & (t <= 1))
    dips = np.flatnonzero((t[1:-1] < t[:-2]) & (t[1:-1] < t[2:])) + 1
    assert len(dips) >= 2
    fsr = float(np.mean(np.diff(wl[dips])))
    # ring_single defaults: 4 um coupling straight, 0.6 um vertical straights
    length = 2 * np.pi * radius + 2 * 4.0 + 2 * 0.6
    assert fsr == pytest.approx(1.55**2 / (3.85 * length), rel=0.01)
