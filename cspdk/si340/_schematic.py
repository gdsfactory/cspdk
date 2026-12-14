"""Schematic symbols for cspdk.si340 cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import (
    _LEFT_RIGHT,
    _SOI_GRATING_PARAMS,
    Schematic,
    sax_model,
    sax_symbol,
)

_MODULE = "cspdk.si340.models"


straight_schematic = sax_symbol(_MODULE, "straight")
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_circular_schematic = sax_symbol(_MODULE, "bend_circular")
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
wire_corner_schematic = sax_symbol(_MODULE, "wire_corner")
taper_schematic = sax_symbol(_MODULE, "taper")
taper_rib_to_strip_schematic = Schematic(
    "taper",
    ["taper", "rib-to-strip"],
    _LEFT_RIGHT,
    models=[
        sax_model(
            "taper_rib_to_strip",
            _MODULE,
            ["o1", "o2"],
            params={
                key: key
                for key in (
                    "length",
                    "width_rib",
                    "width_strip",
                    "width_slab",
                    "cross_section_rib",
                    "cross_section_strip",
                )
            },
        )
    ],
)
mmi1x2_schematic = sax_symbol(_MODULE, "mmi1x2")
mmi2x2_schematic = sax_symbol(_MODULE, "mmi2x2")
coupler_schematic = sax_symbol(_MODULE, "coupler")
grating_coupler_rectangular_schematic = sax_symbol(
    _MODULE, "grating_coupler_rectangular", params=_SOI_GRATING_PARAMS
)
grating_coupler_elliptical_schematic = sax_symbol(
    _MODULE,
    "grating_coupler_elliptical",
    params={
        k: k
        for k in (
            "cross_section",
            "wavelength",
            "grating_line_width",
            "trenches_extra_angle",
        )
    },
)
