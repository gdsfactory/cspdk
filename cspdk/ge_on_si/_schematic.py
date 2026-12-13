"""Schematic symbols for cspdk.ge_on_si cells, linked to SAX models."""

from __future__ import annotations

from cspdk._schematic import (
    _1X2,
    _2X2,
    _LEFT_RIGHT,
    Schematic,
    sax_model,
    sax_symbol,
)

_MODULE = "cspdk.ge_on_si.models"
_TWO_PORTS = ["o1", "o2"]

_RIB_PARAMS = {"width": "width", "cross_section": "cross_section"}
_BEND_PARAMS = {**_RIB_PARAMS, "radius": "radius", "angle": "angle"}

straight_schematic = sax_symbol(
    _MODULE, "straight", params={**_RIB_PARAMS, "length": "length"}
)
bend_euler_schematic = sax_symbol(
    _MODULE, "bend_euler", params={**_BEND_PARAMS, "p": "p"}
)
bend_circular_schematic = sax_symbol(_MODULE, "bend_circular", params=_BEND_PARAMS)
bend_s_schematic = sax_symbol(_MODULE, "bend_s", params={**_RIB_PARAMS, "size": "size"})
taper_schematic = sax_symbol(
    _MODULE,
    "taper",
    params={key: key for key in ("length", "width1", "width2", "cross_section")},
)
edge_coupler_schematic = Schematic(
    "taper",
    ["edge coupler", "experimental"],
    _LEFT_RIGHT,
    models=[
        sax_model(
            "edge_coupler",
            _MODULE,
            _TWO_PORTS,
            params={
                name: name for name in ("taper_length", "facet_width", "facet_length")
            },
        )
    ],
)
ysplitter_schematic = Schematic(
    "mmi-1x2",
    ["splitter", "y-branch", "experimental"],
    _1X2,
    models=[
        sax_model(
            "ysplitter",
            _MODULE,
            ["o1", "o2", "o3"],
            params={"taper_length": "taper_length", "gap": "gap"},
        )
    ],
)
coupler_schematic = Schematic(
    "coupler",
    ["directional coupler", "experimental"],
    _2X2,
    models=[
        sax_model(
            "coupler",
            _MODULE,
            ["o1", "o2", "o3", "o4"],
            params={"length": "length", "gap": "gap"},
        )
    ],
)
