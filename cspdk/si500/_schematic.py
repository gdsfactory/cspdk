"""Schematic symbols for cspdk.si500 cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import _SOI_GRATING_PARAMS, sax_symbol

_MODULE = "cspdk.si500.models"


straight_schematic = sax_symbol(_MODULE, "straight")
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_circular_schematic = sax_symbol(_MODULE, "bend_circular")
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
wire_corner_schematic = sax_symbol(_MODULE, "wire_corner")
taper_schematic = sax_symbol(_MODULE, "taper")
_MMI_PARAMS = {
    key: key
    for key in (
        "width",
        "width_taper",
        "length_taper",
        "length_mmi",
        "width_mmi",
        "gap_mmi",
        "cross_section",
    )
}
mmi1x2_schematic = sax_symbol(_MODULE, "mmi1x2", params=_MMI_PARAMS)
mmi2x2_schematic = sax_symbol(_MODULE, "mmi2x2", params=_MMI_PARAMS)
coupler_schematic = sax_symbol(_MODULE, "coupler")
grating_coupler_rectangular_schematic = sax_symbol(
    _MODULE, "grating_coupler_rectangular", params=_SOI_GRATING_PARAMS
)
grating_coupler_elliptical_schematic = sax_symbol(_MODULE, "grating_coupler_elliptical")
