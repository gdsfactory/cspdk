"""Rectangular grating limits on the etched mask, after snapping to the GDS grid."""

import importlib

import pytest

# Minimum etched width and gap in nm, from the SOI and SiN guideline tables.
LIMITS = {
    "si220": (200, 250),
    "si340": (200, 250),
    "si500": (200, 250),
    "sin200": (200, 200),
    "sin300": (250, 250),
}


def _grating(flavour, width, gap, height=11000, count=4):
    """Specify desired mask dimensions in nm, including the trench overhang."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    settings = {"width_grating": height / 1000 - 1}
    if flavour == "sin200":
        settings = {"width_grating": height / 1000, "width_slab": height / 1000 - 1}
    factory = (
        module.cells.grating_coupler
        if flavour == "si220_ebeam_event"
        else module.cells.grating_coupler_rectangular
    )
    return factory(
        period=(width + gap) / 1000,
        fill_factor=width / (width + gap),
        n_periods=count,
        **settings,
    )


@pytest.mark.parametrize("flavour", LIMITS)
def test_rectangular_limits(flavour):
    """At 20 µm the short-run limits apply, including equality at both edges."""
    width, gap = LIMITS[flavour]
    cell = _grating(flavour, width, gap, height=20000)
    teeth = cell.get_region(cell.ports["o2"].layer).merged()
    boxes = sorted((p.bbox() for p in teeth.each()), key=lambda b: b.left)
    assert len(boxes) == 4
    assert {(b.width(), b.height()) for b in boxes} == {(width, 20000)}
    assert boxes[1].left - boxes[0].right == gap
    with pytest.raises(ValueError, match="width"):
        _grating(flavour, width - 1, gap)
    with pytest.raises(ValueError, match="gap between teeth"):
        _grating(flavour, width, gap - 1)


@pytest.mark.parametrize("flavour", LIMITS)
def test_long_rectangular_trenches(flavour):
    """Long gaps need 350 nm, and long visible SiN trenches need 250 nm."""
    width = 250 if flavour == "sin200" else LIMITS[flavour][0]
    _grating(flavour, width, 350, height=20002)
    with pytest.raises(ValueError, match="gap between teeth"):
        _grating(flavour, width, 349, height=20002)
    with pytest.raises(ValueError, match="width"):
        _grating(flavour, width - 1, 350, height=20002)
    # A single trench has no gap to check.
    _grating(flavour, width, 100, height=20002, count=1)


def test_fractional_pitch_uses_narrowest_drawn_gap():
    """The nominal 250 nm ridge shrinks to 249 nm between some trench pairs."""
    with pytest.raises(ValueError, match="gap between teeth"):
        _grating("si220", 250.6, 250)


def test_ebeam_keeps_its_own_limits():
    """The e-beam event has a separate 200 nm width and space rule."""
    _grating("si220_ebeam_event", 200, 200, height=22000)
    with pytest.raises(ValueError, match="width"):
        _grating("si220_ebeam_event", 199, 200)
