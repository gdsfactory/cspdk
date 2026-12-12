"""Schematic symbols for cspdk.si_sus cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import sax_symbol

_MODULE = "cspdk.si_sus.models"

straight_schematic = sax_symbol(_MODULE, "straight", params={"length": "length"})
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_circular_schematic = sax_symbol(_MODULE, "bend_circular")
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
taper_schematic = sax_symbol(_MODULE, "taper")
grating_coupler_rectangular_schematic = sax_symbol(
    _MODULE, "grating_coupler_rectangular"
)
