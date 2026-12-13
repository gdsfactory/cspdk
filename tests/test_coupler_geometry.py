"""Check the drawn gap and pitch at both ends of directional couplers."""

import importlib

import klayout.db as kdb
import pytest


@pytest.mark.parametrize(
    "flavour,cell,pitch",
    [
        ("si220", "coupler", 4000),
        ("si220", "coupler_rib", 3500),
        ("si220_ebeam_event", "coupler", 3500),
        ("si340", "coupler_rc", 4000),
        ("si500", "coupler", 4000),
        ("sin200", "coupler", 4000),
        ("sin300", "coupler", 4000),
    ],
)
def test_odd_gap(flavour, cell, pitch):
    """An odd gap must not add a one-grid step where the straights meet the bends."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    c = pdk.cells[cell](gap=0.275, length=20.0)
    p = c.ports
    assert p["o2"].iy - p["o1"].iy == p["o3"].iy - p["o4"].iy == pitch
    core = c.get_region(p["o1"].layer, merge=True)
    assert core.count() == 2
    # Include the first nanometre of each bend on both sides of the straight.
    window = kdb.Box(-1, core.bbox().bottom, 20001, core.bbox().top)
    lower, upper = sorted(
        (core & kdb.Region(window)).each(), key=lambda s: s.bbox().bottom
    )
    assert lower.is_box() and upper.is_box()
    assert upper.bbox().bottom - lower.bbox().top == 275
    assert lower.bbox().height() == upper.bbox().height() == p["o1"].iwidth


@pytest.mark.parametrize(
    "flavour", ["si220_ebeam_event", "si340", "si500", "sin200", "sin300"]
)
def test_coupler_port_spacing(flavour):
    """An access pitch at the process limit is valid, even with no offset."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    coupler = module.cells.coupler
    gap = (
        module.TECH.min_space
        if flavour == "si220_ebeam_event"
        else module.tech.TECH.gap_min
    )
    pitch = coupler().ports["o1"].dwidth + gap
    c = coupler(dy=pitch, gap=gap)
    core = c.get_region(c.ports["o1"].layer, merge=True)
    assert core.count() == 2
    assert core.space_check(c.kcl.to_dbu(gap)).is_empty()
    with pytest.raises(ValueError, match="dy"):
        coupler(dy=pitch - 0.001)
    with pytest.raises(ValueError, match="dx"):
        coupler(dx=-30)
