"""Check that a metal wire can overlap itself without shorting two nets.

The west-to-south route crosses itself at the same point as the two
routes in wire_crossing. Both segments belong to one net, so LVS passes.
Removing the redundant loop shortens the wire and still passes.
"""

import gdsfactory as gf

from ._metal import pad, route, schematic


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Compare the loop and the direct elbow against the same pad pair."""
    c = gf.Component()
    west = pad(c, "west", (0, 0), 0)
    south = pad(c, "south", (150, -150), 90)
    loop = [(300, 0), (300, 150), (150, 150)]
    route(c, west, south, waypoints=None if fixed else loop)
    return c, schematic(("west", "south"))
