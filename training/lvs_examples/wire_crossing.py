"""Diagnose a same-layer crossing between two metal routes.

Both wires reach their intended pads, but their intersection on layer
41/0 joins the two nets. Take the south-to-north wire around the east
pad to separate the nets without moving any terminals.
"""

import gdsfactory as gf

from ._metal import pad, route, schematic


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Keep the pad positions fixed while routing the vertical wire."""
    c = gf.Component()
    west = pad(c, "west", (0, 0), 0)
    east = pad(c, "east", (300, 0), 180)
    south = pad(c, "south", (150, -150), 90)
    north = pad(c, "north", (150, 150), 270)
    route(c, west, east)
    detour = [(150, -75), (450, -75), (450, 75), (150, 75)]
    route(c, south, north, waypoints=detour if fixed else None)
    return c, schematic(("west", "east"), ("south", "north"))
