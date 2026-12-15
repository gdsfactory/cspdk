"""Schematic symbols for cspdk.sin300 cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import sax_symbol

_MODULE = "cspdk.sin300.models"


straight_schematic = sax_symbol(_MODULE, "straight")
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_circular_schematic = sax_symbol(
    _MODULE,
    "bend_circular",
    params={k: k for k in ("radius", "angle", "cross_section")},
)
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
wire_corner_schematic = sax_symbol(_MODULE, "wire_corner")
taper_schematic = sax_symbol(_MODULE, "taper")
mmi1x2_schematic = sax_symbol(_MODULE, "mmi1x2")
mmi2x2_schematic = sax_symbol(_MODULE, "mmi2x2")
crossing_schematic = sax_symbol(_MODULE, "crossing")
coupler_schematic = sax_symbol(_MODULE, "coupler")
grating_coupler_rectangular_schematic = sax_symbol(
    _MODULE,
    "grating_coupler_rectangular",
    params={
        key: key
        for key in (
            "cross_section",
            "period",
            "n_periods",
            "fill_factor",
            "length_taper",
            "width_grating",
            "length_grating",
            "grating_offset",
            "teeth_overhang",
            "wavelength",
            "fiber_angle",
        )
    },
)
grating_coupler_elliptical_schematic = sax_symbol(_MODULE, "grating_coupler_elliptical")
