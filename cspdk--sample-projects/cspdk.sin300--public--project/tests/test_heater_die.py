"""Measurement map, matched optics and probe access for the SiN300 heater die."""

import klayout.db as kdb
import pytest
from cspdk.sin300 import LAYER, PDK

from mycspdk.samples.heater_die import (
    heated_straight,
    heater_die,
    heater_mzi,
    write_heater_die,
)


@pytest.mark.parametrize("institution", ["", "A B", "A.B", "X/Y"])
def test_invalid_institution(tmp_path, institution):
    """Reject unsafe top-cell names before creating the file."""
    with pytest.raises(ValueError, match="institution"):
        write_heater_die(tmp_path / "die.gds", institution)


def test_named_top_cell(tmp_path):
    """Preserve letters, digits and underscores in the exported name."""
    PDK.activate()
    path = write_heater_die(tmp_path / "heater.gds", "Lab_14")
    layout = kdb.Layout()
    layout.read(str(path))
    assert layout.top_cell().name == "Cell0_Lab_14"


def test_heater_die() -> None:
    PDK.activate()
    die = heater_die()
    die.get_netlist(recursive=True, on_dangling_port="error")
    assert (die.dxsize, die.dysize) == (11470, 15450)
    assert die.get_region(LAYER.routing_error_marker).is_empty()
    assert die.get_region(LAYER.HEATER, merge=True).count() == 12
    assert die.get_region(LAYER.PAD, merge=True).count() == 24
    circuits = die.get_region(LAYER.NITRIDE, merge=True)
    assert circuits.count() == 18
    assert all(mzi.holes() == 1 for mzi in circuits.each())

    for band in ("C", "O"):
        for length in (200, 400, 800):
            for width in (0, 900, 2000):
                prefix = f"{band}{length}_W{width}_"
                fibres = [die.ports[prefix + name] for name in ("o1", "o3", "o2")]
                assert len({p.dy for p in fibres}) == 1
                assert all(p.port_type == "vertical_te" for p in fibres)
                assert [p.dx - fibres[0].dx for p in fibres] == pytest.approx(
                    [0, 127, 254]
                )
                if width:
                    left, right = die.ports[prefix + "e1"], die.ports[prefix + "e2"]
                    assert right.dx - left.dx == pytest.approx(length - 80)
                    assert left.dy == right.dy > fibres[0].dy


@pytest.mark.parametrize("band", ["C", "O"])
@pytest.mark.parametrize("width", [0.9, 2.0])
def test_matched_optics_and_contacts(band: str, width: float) -> None:
    PDK.activate()
    active = heater_mzi(band, heater_width=width)
    passive = heater_mzi(band, heater_width=0)
    for layer in (LAYER.NITRIDE, LAYER.NITRIDE_ETCH):
        assert (active.get_region(layer) ^ passive.get_region(layer)).is_empty()
    assert passive.get_region(LAYER.HEATER).is_empty()
    assert passive.get_region(LAYER.PAD).is_empty()

    metal = active.get_region(LAYER.PAD, merge=True)
    heater = active.get_region(LAYER.HEATER, merge=True)
    for pad in metal.each():
        assert not (kdb.Region(pad) & heater).is_empty()
        assert sum(pad.inside(active.ports[name].icenter) for name in ("e1", "e2")) == 1

    # Cut across the filament halfway between the two leads.
    box = heater.bbox().enlarged(active.kcl.to_dbu(1.0))
    x = box.center().x
    cut = kdb.Region(kdb.Box(x - 1, box.bottom, x + 1, box.top))
    filament = (cut & heater).bbox()
    guide = (cut & active.get_region(LAYER.NITRIDE)).bbox()
    assert filament.height() * active.kcl.dbu == pytest.approx(width)
    assert filament.center() == guide.center()


def test_heater_contacts_fit_on_arm() -> None:
    PDK.activate()
    with pytest.raises(ValueError, match="fit"):
        heated_straight(length=200, heater_length=200)
