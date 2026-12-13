"""Schematic symbols for cspdk.si_sus cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import Schematic, sax_symbol
from cspdk.si_sus.tech import GRATING

_MODULE = "cspdk.si_sus.models"


def _symbol(name: str, *settings: str) -> Schematic:
    params = {key: key for key in ("cross_section", *settings)}
    return sax_symbol(_MODULE, name, params=params)


straight_schematic = _symbol("straight", "length", "width")
bend_euler_schematic = _symbol("bend_euler", "radius", "angle", "p", "width")
bend_circular_schematic = _symbol("bend_circular", "radius", "angle", "width")
bend_s_schematic = _symbol("bend_s", "size", "width")
taper_schematic = _symbol("taper", "length", "width1", "width2")
grating_coupler_rectangular_schematic = _symbol(
    "grating_coupler_rectangular", *GRATING._fields
)
