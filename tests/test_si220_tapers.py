"""Si220 taper ports and slab geometry across bands."""

import gdsfactory as gf
import klayout.db as kdb
import pytest

from cspdk.si220 import PDK, cells, tech


@pytest.fixture(autouse=True)
def activate_pdk() -> None:
    """Use the Si220 cross-sections for each layout."""
    PDK.activate()


@pytest.mark.parametrize("cross_section", ["strip_oband", "rib_oband"])
def test_taper_matches_input_guide(cross_section: str) -> None:
    """The O-band guide connects to o1 unless the input width is overridden."""
    c = gf.Component()
    guide = c << cells.straight(cross_section=cross_section)
    taper = c << cells.taper(cross_section=cross_section, width2=1.2)
    taper.connect("o1", guide.ports["o2"])
    assert c.get_region("WG", merge=True).count() == 1
    assert taper.ports["o1"].iwidth == 400
    assert taper.ports["o2"].iwidth == 1200
    explicit = cells.taper(cross_section=cross_section, width1=0.45, width2=1.2)
    assert explicit.ports["o1"].iwidth == 450


@pytest.mark.parametrize("band", ["cband", "oband"])
def test_strip_to_ridge_draws_only_the_tapered_slab(band: str) -> None:
    """Selecting the rib cross-section must preserve the strip end of the slab."""
    rib = cells.taper_strip_to_ridge(cross_section=f"rib_{band}")
    strip = cells.taper_strip_to_ridge(cross_section=f"strip_{band}")
    for layer in ("WG", "SLAB"):
        assert (rib.get_region(layer) ^ strip.get_region(layer)).is_empty()


def test_strip_to_ridge_custom_slab() -> None:
    """Use the rib offset on each side of the output unless given a slab width."""
    xs = tech.rib_oband(bbox_layers=("SLAB", "FLOORPLAN"), bbox_offsets=(3.0, 2.0))
    for width, half in ((None, 3300), (8.0, 4000)):
        cell = cells.taper_strip_to_ridge(cross_section=xs, width2=0.6, w_slab2=width)
        expected = kdb.Polygon(
            [
                kdb.Point(0, -200),
                kdb.Point(0, 200),
                kdb.Point(10000, half),
                kdb.Point(10000, -half),
            ]
        )
        assert (cell.get_region("SLAB") ^ kdb.Region(expected)).is_empty()
        assert not cell.get_region("FLOORPLAN").is_empty()


def test_rib_to_strip_requires_a_slab() -> None:
    """A plain strip would silently remove the entire transition."""
    with pytest.raises(ValueError, match="slab"):
        cells.taper_rib_to_strip(cross_section="strip_oband")
