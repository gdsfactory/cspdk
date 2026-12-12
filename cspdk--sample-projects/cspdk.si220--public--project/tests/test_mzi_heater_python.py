"""Check the Si220 MZI from the heater contacts out to the probe pads."""

import klayout.db as kdb
import pytest
from cspdk.si220 import LAYER, PDK

from mycspdk.mzi_heater_python import mzi_heater_python, mzi_heater_with_pads


def test_mzi_heater_ports() -> None:
    """The bare MZI exposes its two contacts and the notebook's delay segments."""
    PDK.activate()
    c = mzi_heater_python()
    netlist = c.get_netlist(on_dangling_port="error")
    assert set(netlist["ports"]) == {"o1", "o2", "o3", "o4", "l_e2", "r_e2"}
    assert {"sl", "sr"} <= netlist["instances"].keys()


@pytest.mark.parametrize("length_heater", [100, 320])
def test_mzi_heater_with_pads(length_heater: float) -> None:
    """Test both outward and inward fanout to the same probe pitch."""
    PDK.activate()
    c = mzi_heater_with_pads(length_heater=length_heater)
    c.get_netlist(recursive=True, on_dangling_port="error")
    assert c.get_region(LAYER.routing_error_marker).is_empty()
    assert c.get_region(LAYER.WG, merge=True).count() == 1

    fibres = sorted(c.ports.filter(port_type="vertical_te"), key=lambda p: p.dx)
    assert [p.name for p in fibres] == ["o2", "o1", "o4", "o3"]
    assert len({p.dy for p in fibres}) == 1
    assert [p.dx - fibres[0].dx for p in fibres] == pytest.approx([0, 127, 254, 381])

    # Count metal islands without the resistive heater, which joins the two pads.
    heater = c.get_region(LAYER.HEATER, merge=True)
    metal = c.get_region(LAYER.PAD, merge=True)
    assert heater.count() == 1
    assert metal.count() == 2
    assert c.ports["e2"].dx - c.ports["e1"].dx == pytest.approx(250)
    for island in metal.each():
        assert sum(island.inside(c.ports[p].icenter) for p in ("e1", "e2")) == 1
        assert not (kdb.Region(island) & heater).is_empty()
