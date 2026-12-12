"""Check the measured paths and pads on the Si500 thermal die."""

import klayout.db as kdb
import pytest
from cspdk.si500 import LAYER, PDK, cells

from mycspdk.samples.thermal_mzi_die import thermal_mzi_die


@pytest.fixture(scope="module")
def chip():
    PDK.activate()
    return thermal_mzi_die()


def test_thermal_die(chip):
    """All connections close and the label polygons avoid devices and pads."""
    chip.get_netlist(recursive=True, on_dangling_port="error")
    assert (chip.dxsize, chip.dysize) == pytest.approx((11470, 4900))
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    labels = chip.get_region(LAYER.LBL)
    assert not labels.is_empty()
    for layer in (LAYER.WG, LAYER.PAD, LAYER.HEATER):
        assert (labels & chip.get_region(layer)).is_empty()


def test_fibre_map(chip):
    """Each MZI joins four fibres through a single interferometer loop."""
    fibres = chip.ports.filter(port_type="vertical_te")
    assert len(fibres) == 32
    paths = {}
    for polygon in chip.get_region(LAYER.WG, merge=True).each():
        ends = frozenset(
            p.name for p in fibres if polygon.inside(kdb.Point(*p.icenter))
        )
        paths[ends] = polygon.holes()
    expected = {frozenset((f"W{row}", f"E{row}")): 0 for row in (0, 13)}
    for side in "WE":
        expected[frozenset((f"{side}_loop_north", f"{side}_loop_south"))] = 0
    for row in range(1, 13, 2):
        expected[frozenset((f"W{row}", f"W{row + 1}", f"E{row}", f"E{row + 1}"))] = 1
    assert paths == expected


def test_optical_twins(chip):
    """The six heated rows repeat the passive optical masks 1.5 mm north."""
    dbu = chip.kcl.to_dbu
    # Crop just inside the packaging loopbacks, halfway between grating rows.
    window = kdb.Region(kdb.DBox(-5330, -1475, 5330, 25).to_itype(chip.kcl.dbu))
    for layer in (LAYER.WG, LAYER.SLAB, LAYER.GRA):
        mask = chip.get_region(layer)
        passive = mask & window
        heated = mask & window.moved(0, dbu(1500))
        assert (passive.moved(0, dbu(1500)) ^ heated).is_empty()


def test_probe_connections(chip):
    """Trace each filament to its own two metal islands and probe centres."""
    metal = chip.get_region(LAYER.PAD, merge=True)
    assert metal.count() == 62
    assert (cells.die().get_region(LAYER.PAD) - metal).is_empty()
    assert len(chip.ports.filter(port_type="pad")) == 6
    heaters = chip.get_region(LAYER.HEATER, merge=True)
    assert heaters.count() == 3
    guides = chip.get_region(LAYER.WG, merge=True)
    for source, left in (("W7", 7), ("W9", 15), ("W11", 23)):
        launch = kdb.Point(*chip.ports[source].icenter)
        guide = kdb.Region(next(path for path in guides.each() if path.inside(launch)))
        heater = heaters.interacting(guide)
        assert heater.count() == 1
        leads = metal.interacting(heater)
        assert leads.count() == 2
        for i, lead in enumerate(sorted(leads.each(), key=lambda p: p.bbox().left)):
            pad = chip.ports[f"N{left + i}"]
            assert lead.inside(kdb.Point(*pad.icenter))
            assert (kdb.Region(lead) & heater).area() == chip.kcl.to_dbu(20) ** 2

        filament = heater - leads
        arm = filament & guide
        assert arm.count() == 1
        # The upper arm borders the top of the gap enclosed by the MZI.
        assert arm.bbox().bottom == guide.holes().bbox().top
        assert filament.bbox().width() == arm.bbox().width() == chip.kcl.to_dbu(280)
        assert filament.bbox().height() == chip.kcl.to_dbu(4)
        assert arm.bbox().center() == filament.bbox().center()
