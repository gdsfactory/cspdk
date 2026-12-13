"""Geometry checks for custom passive bends."""

import importlib

import pytest

from cspdk import si220, si220_ebeam_event, si_sus, sin300


def test_ebeam_zero_offset_s_bend_is_straight() -> None:
    """The zero-offset limit has the same mask and length as a straight."""
    si220_ebeam_event.PDK.activate()
    cells = si220_ebeam_event.cells
    bend = cells.bend_s(size=(100, 0))
    straight = cells.straight(length=100)
    assert (bend.get_region("WG") ^ straight.get_region("WG")).is_empty()
    assert bend.ports["o2"].center == (100, 0)
    assert bend.info["length"] == 100
    with pytest.raises(ValueError, match="positive length"):
        cells.bend_s(size=(0, 0))


def test_suspended_s_bend_needs_positive_slot_span() -> None:
    """Negative offsets retain all 72 slot pairs when the span is positive."""
    si_sus.PDK.activate()
    for dx in (0, -100):
        with pytest.raises(ValueError, match="dx must be positive"):
            si_sus.cells.bend_s(size=(dx, 1))
    bend = si_sus.cells.bend_s(size=(40, -8))
    assert bend.ports["o2"].center == (40, -8)
    assert bend.get_region("WG").count() == 144


def test_sin300_circular_bend_radius() -> None:
    """The core needs a positive inner radius and must respect explicit minima."""
    sin300.PDK.activate()
    for radius in (-80, 0, 0.6):
        with pytest.raises(ValueError, match="half the waveguide width"):
            sin300.cells.bend_circular(radius=radius)
    xs = sin300.tech.xs_no(radius_min=40)
    with pytest.raises(ValueError, match="radius_min"):
        sin300.cells.bend_circular(radius=35, cross_section=xs)


def test_sin300_circular_bend_requires_core_area() -> None:
    """A half turn sampled at only the two ports collapses to a line."""
    sin300.PDK.activate()
    bend = sin300.cells.bend_circular
    with pytest.raises(ValueError, match="two points"):
        bend(angle=180, npoints=1)
    with pytest.raises(ValueError, match="Empty bend"):
        bend(angle=180, npoints=2)
    half_turn = bend(angle=180)
    assert half_turn.ports["o2"].center == (0, 160)
    assert half_turn.get_region("NITRIDE").area() > 0


@pytest.mark.parametrize(
    "flavour",
    [
        "si220",
        "si340",
        "si500",
        "sin200",
        "sin300",
        "ge_on_si",
        "si_sus",
        "si220_ebeam_event",
    ],
)
def test_explicit_zero_radius_is_not_a_default(flavour):
    """A radius sweep must not silently draw the default bend at zero."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    for name in ("bend_euler", "bend_circular"):
        if name in pdk.cells:
            with pytest.raises(ValueError, match="radius"):
                pdk.cells[name](radius=0)


def test_si220_half_turn_requires_core_area():
    """Two points cannot form a semicircular guide."""
    si220.PDK.activate()
    with pytest.raises(ValueError, match="Empty bend"):
        si220.cells.bend_circular(angle=180, npoints=2)


@pytest.mark.parametrize("name", ["bend_circular", "bend_euler", "bend_s"])
def test_suspended_bend_width(name):
    """The etch slots must leave at least 180 nm of suspended core."""
    si_sus.PDK.activate()
    with pytest.raises(ValueError, match="suspended width"):
        si_sus.PDK.cells[name](width=0.178)


@pytest.mark.parametrize("flavour", ["si340", "si500", "si_sus"])
@pytest.mark.parametrize("name", ["bend_circular", "bend_euler", "bend_s"])
def test_explicit_zero_bend_width_is_not_a_default(flavour, name):
    """A width sweep must report a zero-width core instead of drawing the default."""
    pdk = importlib.import_module(f"cspdk.{flavour}").PDK
    pdk.activate()
    with pytest.raises(ValueError, match="width"):
        pdk.cells[name](width=0)
