"""Check the Ge-on-Si test die at both dicing strips."""

import gdsfactory as gf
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


def test_facet_labels() -> None:
    """Identify the reference and all nine taper pairs without crossing a rib."""
    PDK.activate()
    chip = edge_coupler_die()
    labels = chip.get_region(LAYER.LBL)
    assert (labels & chip.get_region(LAYER.WG)).is_empty()
    for row in range(10):
        text = "REF"
        if row:
            width = (10, 10.5, 11)[(row - 1) // 3]
            length = (250, 500, 1000)[(row - 1) % 3]
            text = f"EC{row}  W{width:g} um  L{length} um"
        glyphs = gf.c.text_rectangular(text, size=4, layer=LAYER.LBL)
        y = chip.ports[f"west_{row}"].dy + 100
        expected = glyphs.get_region(LAYER.LBL)
        expected.move(
            chip.kcl.to_dbu(-1000 - glyphs.dx), chip.kcl.to_dbu(y - glyphs.dy)
        )
        assert (expected - labels).is_empty()
