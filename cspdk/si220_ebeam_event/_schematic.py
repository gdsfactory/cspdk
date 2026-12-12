"""Schematic symbols for cspdk.si220_ebeam_event cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import (
    _GRATING,
    _LEFT_RIGHT,
    Schematic,
    sax_model,
    sax_symbol,
)

_MODULE = "cspdk.si220_ebeam_event.models"
_TWO_PORTS = ["o1", "o2"]

straight_schematic = sax_symbol(_MODULE, "straight", params={"length": "length"})
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_circular_schematic = sax_symbol(_MODULE, "bend_circular")
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
coupler_schematic = sax_symbol(_MODULE, "coupler")
coupler_ring_schematic = sax_symbol(_MODULE, "coupler_ring")
# Composite: simulated from its netlist (coupler_ring, straights and bends).
ring_single_schematic = Schematic("ring-single", ["ring", "single"], _LEFT_RIGHT)
grating_coupler_schematic = Schematic(
    "grating-coupler",
    ["grating-coupler", "rectangular"],
    _GRATING,
    models=[sax_model("grating_coupler", _MODULE, _TWO_PORTS)],
)
