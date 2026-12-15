"""Schematic symbols for cspdk.sin200 cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import sax_symbol
from cspdk.sin200.tech import _ELLIPTICAL, _RECTANGULAR

_MODULE = "cspdk.sin200.models"


straight_schematic = sax_symbol(_MODULE, "straight")
bend_euler_schematic = sax_symbol(_MODULE, "bend_euler")
bend_s_schematic = sax_symbol(_MODULE, "bend_s")
wire_corner_schematic = sax_symbol(_MODULE, "wire_corner")
taper_schematic = sax_symbol(
    _MODULE,
    "taper",
    params={k: k for k in ("length", "width1", "width2", "cross_section")},
)
mmi1x2_schematic = sax_symbol(_MODULE, "mmi1x2")
mmi2x2_schematic = sax_symbol(_MODULE, "mmi2x2")
coupler_schematic = sax_symbol(_MODULE, "coupler")
grating_coupler_rectangular_schematic = sax_symbol(
    _MODULE,
    "grating_coupler_rectangular",
    params={
        key: key
        for key in (
            "cross_section",
            "n_periods",
            "length_taper",
            *_RECTANGULAR["xs_n780"],
        )
    },
)
grating_coupler_elliptical_schematic = sax_symbol(
    _MODULE,
    "grating_coupler_elliptical",
    params={key: key for key in ("cross_section", *_ELLIPTICAL["xs_n780"])},
)
