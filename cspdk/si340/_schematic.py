"""Schematic symbols for cspdk.si340 cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import (
    _2X2,
    _LEFT_RIGHT,
    _MZI_1X2,
    _PAD,
    Schematic,
    sax_model,
    sax_symbol,
)

_MODULE = "cspdk.si340.models"


straight_schematic = sax_symbol(_MODULE, "straight", params={"length": "length"})
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_circular_schematic = sax_symbol(_MODULE, "bend_circular")
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
wire_corner_schematic = sax_symbol(_MODULE, "wire_corner")
taper_schematic = sax_symbol(_MODULE, "taper")
taper_rib_to_strip_schematic = Schematic(
    "taper",
    ["taper", "rib-to-strip"],
    _LEFT_RIGHT,
    models=[sax_model("taper_rib_to_strip", _MODULE, ["o1", "o2"])],
)
mmi1x2_schematic = sax_symbol(_MODULE, "mmi1x2")
mmi2x2_schematic = sax_symbol(_MODULE, "mmi2x2")
coupler_schematic = sax_symbol(_MODULE, "coupler")
coupler_straight_schematic = Schematic(
    "coupler",
    ["coupler", "straight"],
    _2X2,
    # No calibrated model is available for this individual coupler section.
)
grating_coupler_rectangular_schematic = sax_symbol(
    _MODULE, "grating_coupler_rectangular"
)
grating_coupler_elliptical_schematic = sax_symbol(_MODULE, "grating_coupler_elliptical")
mzi_schematic = Schematic("mzi-1x2", ["mzi"], _MZI_1X2)
pad_schematic = Schematic("pad", ["pad"], _PAD)
