"""Check the physical fibre-to-fibre paths on the Si500 test die."""

import klayout.db as kdb
import pytest
from cspdk.si500 import LAYER, PDK

from mycspdk.samples.coupler_gap_sweep import coupler_gap_sweep


@pytest.mark.parametrize(
    "settings",
    [{}, {"gaps": (0.200, 0.250)}, {"cross_section": "xs_ro500", "gaps": (0.236,)}],
)
def test_fibre_connections(settings):
    """Every waveguide connects the intended pair of gratings on the drawn mask."""
    PDK.activate()
    chip = coupler_gap_sweep(**settings)
    assert (chip.dxsize, chip.dysize) == pytest.approx((11470, 4900))
    assert chip.get_region(LAYER.routing_error_marker).is_empty()
    assert len(chip.ports.filter(port_type="vertical_te")) == 32
    wg = chip.get_region(LAYER.WG).merged()
    assert (chip.get_region(LAYER.LBL) & wg).is_empty()
    assert wg.space_check(chip.kcl.to_dbu(0.2)).is_empty()
    paths = [
        sorted(p.name for p in chip.ports if polygon.inside(kdb.Point(*p.icenter)))
        for polygon in wg.each()
    ]
    expected = [[f"E{i}", f"W{i}"] for i in range(14)]
    expected += [[f"{side}_loop_north", f"{side}_loop_south"] for side in "EW"]
    assert sorted(paths) == sorted(expected)


def test_sweep_draws_requested_gaps():
    """A vertical cut through the coupling regions reads the gaps in row order."""
    PDK.activate()
    gaps = (0.200, 0.230, 0.250)
    chip = coupler_gap_sweep(gaps=gaps)
    wg = chip.get_region(LAYER.WG)
    cut = wg & kdb.Region(kdb.Box(-1, wg.bbox().bottom, 1, wg.bbox().top))
    rows = sorted((p.bbox() for p in cut.each()), key=lambda box: box.bottom)
    assert len(rows) == 14
    for i, gap in enumerate(gaps):
        lower, upper = rows[2 * i + 1 : 2 * i + 3]
        assert upper.bottom - lower.top == chip.kcl.to_dbu(gap)


@pytest.mark.parametrize("gaps", [(), (0.25,) * 7])
def test_sweep_capacity(gaps):
    PDK.activate()
    with pytest.raises(ValueError, match="one to six"):
        coupler_gap_sweep(gaps=gaps)
