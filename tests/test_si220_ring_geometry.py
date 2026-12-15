"""Check Si220 ring masks and propagation along the through bus."""

import importlib

import numpy as np
import pytest

from cspdk.si220 import PDK, cells


@pytest.fixture(autouse=True)
def activate() -> None:
    """Build the rings with the Si220 factories."""
    PDK.activate()


@pytest.mark.parametrize("factory", [cells.ring_single, cells.ring_double])
@pytest.mark.parametrize("length", [0.0, 0.0001])
def test_ring_requires_a_drawn_bus(factory, length):
    """Two coincident ports cannot serve as the ends of a bus waveguide."""
    with pytest.raises(ValueError, match="bus"):
        factory(length_x=length, length_extension=length)


@pytest.mark.parametrize("factory", [cells.ring_single, cells.ring_double])
def test_vertical_length(factory):
    """Zero removes the two vertical straights, while negative length is invalid."""
    with pytest.raises(ValueError, match="length_y"):
        factory(length_y=-1)
    ring = factory(length_y=0, length_x=0, length_extension=8)
    guides = ring.get_region("WG").merged()
    assert sum(p.holes() for p in guides.each()) == 1
    assert ring.ports["o2"].dx - ring.ports["o1"].dx == pytest.approx(16)


@pytest.mark.parametrize("bend", ["bend_circular", cells.bend_circular])
def test_circular_ring(bend):
    """A circular ring has a closed core, a distinct bus and the requested gap."""
    ring = cells.ring_single(bend=bend, radius=25, gap=0.24, cross_section="rib_oband")
    bus, loop = sorted(ring.get_region("WG").merged().each(), key=lambda p: p.holes())
    assert bus.holes() == 0 and loop.holes() == 1
    assert loop.bbox().bottom - bus.bbox().top == ring.kcl.to_dbu(0.24)
    assert sum(ref.cell.function_name == "bend_circular" for ref in ring.insts) == 2
    assert ring.ports["o1"].dx == pytest.approx(bus.bbox().left * ring.kcl.dbu)
    assert ring.ports["o2"].dx == pytest.approx(bus.bbox().right * ring.kcl.dbu)


def test_circular_bend_rejects_euler_fraction():
    """A circular bend cannot implement a nonzero Euler fraction."""
    with pytest.raises(ValueError, match="nonzero p"):
        cells.ring_single(bend="bend_circular", p=0.5)


@pytest.mark.parametrize("extension", [None, 10.0, 0.0])
def test_ring_bus_phase_matches_drawn_span(extension):
    """Infer each bus extension from the O-band add-drop ring's through ports."""
    settings = dict(radius=30, length_x=4, gap=0.3, cross_section="strip_oband")
    ring = cells.ring_double(length_extension=extension, **settings)
    span = ring.ports["o2"].dx - ring.ports["o1"].dx
    model = PDK.models["coupler_ring"]
    actual = model(wl=1.31, length_extension=extension, **settings)
    bare = model(wl=1.31, length_extension=0, **settings)
    extra = PDK.models["straight"](
        wl=1.31, length=(span - settings["length_x"]) / 2, cross_section="strip_oband"
    )["o1", "o2"]

    # Shortening the bus also changes the overlap with the turns.
    # The determinant cancels the signed coupling terms, leaving the bus delay.
    def determinant(s):
        return s["o1", "o4"] * s["o2", "o3"] - s["o1", "o3"] * s["o2", "o4"]

    np.testing.assert_allclose(determinant(actual), determinant(bare) * extra**2)


@pytest.mark.parametrize("flavour", ["si220", "si220_ebeam_event"])
def test_ring_gap_on_single_grid(flavour):
    """Odd gaps must survive the bend-to-straight joins at both ends."""
    module = importlib.import_module(f"cspdk.{flavour}")
    module.PDK.activate()
    for gap_nm in (225, 345):
        ring = module.cells.ring_single(gap=gap_nm / 1000)
        bus, loop = sorted(
            ring.get_region("WG", merge=True).each(), key=lambda p: p.holes()
        )
        assert loop.holes() == 1
        assert loop.bbox().bottom - bus.bbox().top == gap_nm


def test_independent_bus_gaps():
    """The upper and lower couplers can use different odd gaps."""
    ring = cells.ring_double(gap_bot=0.225, gap_top=0.345)
    bottom, loop, top = sorted(
        ring.get_region("WG", merge=True).each(), key=lambda p: p.bbox().bottom
    )
    assert loop.holes() == 1
    assert loop.bbox().bottom - bottom.bbox().top == 225
    assert top.bbox().bottom - loop.bbox().top == 345
