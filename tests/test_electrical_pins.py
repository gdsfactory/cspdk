"""Check logical DC pins against the metal nets a layout extractor sees."""

import xml.etree.ElementTree as ET

import klayout.db as kdb
import pytest

from cspdk import si220, si340, si500, sin200, sin300

METAL_PLATFORMS = (si220, si340, si500, sin200, sin300)
PAD_CELLS = {
    "compass": {"pad"},
    "pad": {"pad"},
    "rectangle": {"pad"},
    "wire_corner": {"e1", "e2"},
}
SI220_PINS = {
    "bend_metal": {"e1", "e2"},
    "bend_s_metal": {"e1", "e2"},
    "pad": {"pad"},
    "straight_metal": {"e1", "e2"},
    "taper_metal": {"e1", "e2"},
    "via_stack_heater_mtop": {"pad"},
    "wire_corner": {"e1", "e2"},
    "wire_corner45": {"e1", "e2"},
    "wire_corner45_straight": {"e1", "e2"},
}


@pytest.mark.parametrize("platform", METAL_PLATFORMS, ids=lambda p: p.__name__)
def test_metal_pins(platform):
    """Each metal cell exposes its contact or wire ends as DC pins."""
    platform.PDK.activate()
    for name, expected in (SI220_PINS if platform is si220 else PAD_CELLS).items():
        cell = platform.PDK.cells[name]()
        assert {pin.name for pin in cell.pins} == expected, name
        assert all(pin.pin_type == "DC" for pin in cell.pins), name


@pytest.mark.parametrize("platform", METAL_PLATFORMS, ids=lambda p: p.__name__)
def test_pad_connectivity(platform):
    """The PDK and shipped KLayout technologies must trace only pad metal."""
    assert platform.PDK.connectivity == platform.tech.CONNECTIVITY == [("PAD", "PAD")]
    path = platform.PATH.klayout / "tech.lyt"
    if path.exists():
        connections = ET.parse(path).findall(".//connectivity//connection")
        assert {conn.text for conn in connections} == {"PAD,,PAD"}


@pytest.mark.parametrize(
    "platform,name,ports",
    [
        (si220, "heater", ("e1", "e2")),
        (sin200, "heater", ("e1", "e2")),
        (sin300, "heater", ("e1", "e2")),
        (si220, "straight_heater_metal", ("l_e", "r_e")),
        (si220, "straight_heater_meander", ("l_e", "r_e")),
        (si220, "spiral_racetrack_heater", ("top_e", "bot_e")),
    ],
)
def test_heater_terminals(platform, name, ports):
    """Each heater has two DC pins, one per metal island, joined only by TiN."""
    platform.PDK.activate()
    cell = platform.PDK.cells[name]()
    pins = {pin.name: pin for pin in cell.pins}
    assert set(pins) == {"l", "r"}
    # Extract the merged metal so repeated contact instances get distinct net IDs.
    layout = kdb.LayoutToNetlist(cell.name, cell.kcl.dbu)
    metal = cell.get_region("PAD", merge=True)
    layout.register(metal, "PAD")
    layout.connect(metal)
    layout.extract_netlist()
    heater = cell.get_region("HEATER", merge=True)
    assert heater.count() == 1
    assert metal.count() == 2
    assert all(not (kdb.Region(pad) & heater).is_empty() for pad in metal.each())

    nets = set()
    for terminal, prefix in zip(("l", "r"), ports, strict=True):
        pin = pins[terminal]
        assert pin.pin_type == "DC"
        assert {p.name for p in pin.ports} == {
            p.name for p in cell.ports if p.name.startswith(prefix)
        }
        ids = {
            layout.probe_net(metal, kdb.DPoint(*p.dcenter)).cluster_id
            for p in pin.ports
        }
        assert len(ids) == 1
        nets.update(ids)
    assert len(nets) == 2


@pytest.mark.parametrize("platform", METAL_PLATFORMS, ids=lambda p: p.__name__)
def test_rectangular_pad(platform):
    """The probe stays centred as the four bonding edges move independently."""
    platform.PDK.activate()
    pad = platform.cells.pad(size=(120, 80))
    assert pad.get_region(platform.LAYER.PAD).bbox() == kdb.DBox(
        -60, -40, 60, 40
    ).to_itype(pad.kcl.dbu)
    assert {pin.name for pin in pad.pins} == {"pad"}
    for name, center, width in (
        ("e1", (-60, 0), 80),
        ("e2", (0, 40), 120),
        ("e3", (60, 0), 80),
        ("e4", (0, -40), 120),
        ("pad", (0, 0), 80),
    ):
        port = pad.ports[name]
        assert tuple(port.center) == center
        assert port.width == width
        assert port.layer == platform.LAYER.PAD
