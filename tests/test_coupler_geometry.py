"""Check the drawn gap and pitch at both ends of directional couplers."""

import importlib

import gdsfactory as gf
import klayout.db as kdb
import pytest

from cspdk import si220, si340


def test_si220_rib_coupler_profile():
    """A strip core with rib access bends has no matching circuit model."""
    si220.PDK.activate()
    with pytest.raises(ValueError, match="rib cross-section"):
        si220.cells.coupler_rib(cross_section="strip_cband")


@pytest.mark.parametrize("band,span", [("sc", 15), ("so", 15), ("rc", 30)])
def test_si340_coupler_span(band, span):
    """Resolve the profile before caching, including calls from extracted settings."""
    si340.PDK.activate()
    xs = f"xs_{band}340"
    preset = si340.PDK.cells[f"coupler_{band}"]()
    generic = si340.cells.coupler(cross_section=xs)
    assert generic.settings.dx == span
    assert generic.dxsize == 20 + 2 * span
    assert generic.name == preset.name
    assert generic.name == si340.cells.coupler(dx=span, cross_section=xs).name
    assert generic.info["min_bend_radius"] >= gf.get_cross_section(xs).radius_min


def test_si340_coupler_span_overrides():
    """An explicit span takes precedence in both positional and keyword calls."""
    si340.PDK.activate()
    positional = si340.cells.coupler(0.25, 18, 4, 35, "xs_rc340")
    assert positional.settings.dx == 35
    assert positional.name == si340.cells.coupler_rc(0.25, 18, 4, 35).name
    assert positional.name == si340.cells.coupler_rc(gap=0.25, length=18, dx=35).name
    with pytest.raises(ValueError, match="dx"):
        si340.cells.coupler_rc(dx=0)


def test_si340_coupler_custom_cross_sections():
    """Named rib width overrides keep their span and anonymous guides still work."""
    si340.PDK.activate()
    rib = si340.tech.xs_rc340(width=0.78)
    anonymous = gf.cross_section.cross_section(width=0.5, layer=si340.LAYER.WG)
    for xs, span in [(rib, 30), (anonymous, 15)]:
        cell = si340.cells.coupler(cross_section=xs)
        assert cell.settings.dx == span
        assert cell.ports["o1"].dwidth == pytest.approx(xs.width)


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


@pytest.mark.parametrize("flavour", ["si340", "si500", "sin300"])
def test_elliptical_custom_cross_section(flavour):
    """An anonymous guide keeps the original C-band defaults."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    factory = pdk.cells["grating_coupler_elliptical"]
    default = factory()
    port = default.ports["o1"]
    xs = gf.cross_section.cross_section(width=port.dwidth, layer=port.layer, radius=100)
    custom = factory(cross_section=xs)
    assert custom.settings.wavelength == 1.55
    assert custom.ports["o1"].iwidth == port.iwidth
    assert custom.settings.grating_line_width == default.settings.grating_line_width
