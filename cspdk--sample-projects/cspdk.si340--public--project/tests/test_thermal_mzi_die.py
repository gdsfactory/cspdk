"""Geometry and connectivity checks for the Si340 thermal MZI matrix."""

import klayout.db as kdb
import pytest
from cspdk.si340 import LAYER, PDK

from mycspdk.samples.thermal_mzi_die import thermal_mzi, thermal_mzi_die


def test_thermal_die() -> None:
    """All twelve MZIs fit the half die and have complete optical routing."""
    PDK.activate()
    die = thermal_mzi_die()
    die.get_netlist(recursive=True, on_dangling_port="error")
    assert (die.dxsize, die.dysize) == pytest.approx((5500, 4900))
    assert die.get_region(LAYER.routing_error_marker).is_empty()
    assert die.get_region(LAYER.WG, merge=True).count() == 12
    assert die.get_region(LAYER.PAD, merge=True).count() == 18
    assert die.get_region(LAYER.HEATER, merge=True).count() == 9
    assert (die.get_region(LAYER.GRA) - die.get_region(LAYER.SLAB)).is_empty()
    for delay in (0, 50, 100):
        for length in (0, 100, 200, 400):
            prefix = f"H{length}_D{delay}_"
            device = die.insts[prefix[:-1]]
            label = die.insts[f"label_{device.name}"]
            assert label.dx == pytest.approx(device.dx)
            assert label.dxsize < 1270  # Keep the entire text inside its column.
            assert label.dymin > device.dymax
            fibres = [die.ports[prefix + name] for name in ("o1", "o3", "o2")]
            assert len({p.dy for p in fibres}) == 1
            assert [p.dx - fibres[0].dx for p in fibres] == pytest.approx([0, 127, 254])


@pytest.mark.parametrize("length", [100, 200, 400])
@pytest.mark.parametrize("delay", [0, 50, 100])
def test_pad_connections(length: int, delay: int) -> None:
    """Follow each input fibre to its heated arm and both labelled pads."""
    PDK.activate()
    die = thermal_mzi_die()
    prefix = f"H{length}_D{delay}_"
    launch = kdb.Point(*die.ports[prefix + "o1"].icenter)
    guides = die.get_region(LAYER.WG, merge=True)
    guide = kdb.Region(next(path for path in guides.each() if path.inside(launch)))
    heater = die.get_region(LAYER.HEATER, merge=True).interacting(guide)
    assert heater.count() == 1
    leads = die.get_region(LAYER.PAD, merge=True).interacting(heater)
    assert leads.count() == 2
    pads = [die.ports[prefix + name] for name in ("e1", "e2")]
    assert pads[1].dx - pads[0].dx == pytest.approx(500)
    for lead, pad in zip(
        sorted(leads.each(), key=lambda p: p.bbox().left), pads, strict=True
    ):
        assert lead.inside(kdb.Point(*pad.icenter))
        assert (kdb.Region(lead) & heater).area() == die.kcl.to_dbu(20) ** 2

    filament = heater - leads
    arm = filament & guide
    assert arm.count() == 1
    # The upper arm borders the top of the gap enclosed by the MZI.
    assert arm.bbox().bottom == guide.holes().bbox().top
    assert filament.bbox().width() == arm.bbox().width() == die.kcl.to_dbu(length)
    assert filament.bbox().height() == die.kcl.to_dbu(2.5)
    assert arm.bbox().center() == filament.bbox().center()


def test_passive_reference() -> None:
    """Removing the heater preserves the interferometer and fibre locations."""
    PDK.activate()
    reference = thermal_mzi(heater_length=0)
    active = thermal_mzi()
    for layer in (LAYER.WG, LAYER.GRA, LAYER.SLAB):
        assert (reference.get_region(layer) ^ active.get_region(layer)).is_empty()
    for layer in (LAYER.HEATER, LAYER.PAD):
        assert reference.get_region(layer).is_empty()
