"""Check the optional south-facing output of the Si220 racetrack spiral."""

import gdsfactory as gf
import klayout.db as kdb
import pytest

from cspdk import si220


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"spacings": (2.0, 2.0, 2.0)},
        {"min_radius": 15, "cross_section": "strip_oband", "straight_length": 50},
        {"cross_section": "rib_cband", "straight_length": 100},
    ],
)
def test_racetrack_output_turn(settings):
    """The new path clears all turns and contributes its full length."""
    si220.PDK.activate()
    core = si220.cells.spiral_racetrack(**settings)
    spiral = si220.cells.spiral_racetrack(extra_90_deg_bend=True, **settings)
    wg = spiral.get_region("WG").merged()
    (guide,) = list(wg.each())
    assert guide.holes() == 0
    assert wg.space_check(spiral.kcl.to_dbu(si220.tech.TECH.gap_min)).is_empty()
    assert (core.get_region("WG") - wg).is_empty()
    assert spiral.ports["o1"].icenter == core.ports["o1"].icenter
    start, end = core.ports["o2"], spiral.ports["o2"]
    assert end.orientation == 270
    x, y = end.icenter
    half = end.iwidth // 2
    assert kdb.Box(x - half, y, x + half, y) in {e.bbox() for e in wg.edges().each()}

    radius = start.dy - end.dy
    lead = abs(end.dx - start.dx) - radius
    if start.orientation == 180:
        assert start.dx - lead < core.dxmin
    else:
        assert lead == pytest.approx(0)
    turn = gf.path.euler(radius=radius, angle=90, p=0.5, use_eff=True)
    assert spiral.info["length"] == pytest.approx(
        core.info["length"] + lead + turn.length(), abs=0.001
    )
