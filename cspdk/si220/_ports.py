"""Optical, fibre and electrical port conventions shared by Run 50 cells."""

import gdsfactory as gf
from gdsfactory.typings import LayerSpec

_FIBER_PORT_WIDTH = 10.0  # um, fibre mode-field diameter


def _add_optical_port(
    c: gf.Component,
    name: str,
    center: tuple[float, float],
    orientation: float,
    cross_section: str = "strip_cband",
) -> None:
    """Add a waveguide port with the width and layer of ``cross_section``."""
    c.add_port(
        name, center=center, orientation=orientation, cross_section=cross_section
    )


def _add_fiber_port(
    c: gf.Component, name: str, center: tuple[float, float], orientation: float
) -> None:
    """Add a grating-coupler fibre port at the centre of the grating teeth."""
    c.add_port(
        name,
        center=center,
        orientation=orientation,
        width=_FIBER_PORT_WIDTH,
        layer="GRA",
        port_type="vertical_te",
    )


def _add_pad_port(
    c: gf.Component,
    name: str,
    center: tuple[float, float],
    orientation: float,
    width: float,
    layer: LayerSpec = "PAD",
) -> None:
    """Add an electrical port on the outer edge of a contact pad on ``layer``."""
    c.add_port(
        name,
        center=center,
        orientation=orientation,
        width=width,
        layer=layer,
        port_type="electrical",
    )
