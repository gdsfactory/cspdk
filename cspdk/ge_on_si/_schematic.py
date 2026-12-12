"""Schematic symbols for cspdk.ge_on_si cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import sax_symbol

_MODULE = "cspdk.ge_on_si.models"

straight_schematic = sax_symbol(_MODULE, "straight", params={"length": "length"})
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_circular_schematic = sax_symbol(_MODULE, "bend_circular")
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
taper_schematic = sax_symbol(_MODULE, "taper", params={"length": "length"})
