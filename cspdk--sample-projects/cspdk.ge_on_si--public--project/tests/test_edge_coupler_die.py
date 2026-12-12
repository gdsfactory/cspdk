"""Check the Ge-on-Si test die at both dicing strips."""

import pytest
from cspdk.ge_on_si import LAYER, PDK

from mycspdk.samples.edge_coupler_die import edge_coupler_die


def test_edge_coupler_die() -> None:
    """Ten distinct waveguides reach both facets at full width."""
    PDK.activate()
    c = edge_coupler_die()
    c.get_netlist(recursive=True, on_dangling_port="error")
    wg = c.get_region(LAYER.WG, merge=True)
    assert wg.count() == 10
    assert (wg - c.get_region(LAYER.FLOORPLAN)).is_empty()
    tips = wg & c.get_region(LAYER.BLEED)
    assert tips.count() == 20
    widths = [3.2, 10, 10, 10, 10.5, 10.5, 10.5, 11, 11, 11]
    assert tips.area() * c.kcl.dbu**2 == pytest.approx(2 * 35 * sum(widths))
    for row, width in enumerate(widths):
        for side, x in (("west", -5735), ("east", 5735)):
            port = c.ports[f"{side}_{row}"]
            assert port.dcenter == (x, (row - 4.5) * 250)
            assert port.width == width
