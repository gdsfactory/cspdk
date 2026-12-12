"""Find an accidental metal bridge between two independent wires.

A top-level polygon touches both wires, so Elvis reports two overlaps
and one unexpected net joining all four pads. Remove that polygon to
restore the two separate left-to-right connections.
"""

import gdsfactory as gf

from cspdk.si220 import LAYER, cells

from ._metal import parallel_traces, schematic


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Draw the bridge midway between the left and right pads."""
    c = parallel_traces(cells.straight_metal(length=300))
    if not fixed:
        c.add_polygon([(145, 0), (155, 0), (155, 200), (145, 200)], layer=LAYER.PAD)
    return c, schematic(("lower_left", "lower_right"), ("upper_left", "upper_right"))
