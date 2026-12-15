"""Trace an overlap back to the lower wire's child cell.

The two pad pairs and their routes look correct at the top level. Inside
the lower route a metal spur reaches the upper wire, merging the nets.
Remove the spur in the child cell, keeping both external ports in place.
"""

import gdsfactory as gf

from cspdk.si220 import LAYER, cells

from ._metal import parallel_traces, schematic


@gf.cell
def lower_trace(*, fixed: bool = False) -> gf.Component:
    """Keep the wire ports identical with and without the spur."""
    c = gf.Component()
    trace = c.add_ref(cells.straight_metal(length=300), name="trace")
    c.add_ports(trace.ports)
    if not fixed:
        c.add_polygon([(145, 0), (155, 0), (155, 200), (145, 200)], layer=LAYER.PAD)
    return c


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Compare both traces against two independent pad pairs."""
    c = parallel_traces(lower_trace(fixed=fixed))
    return c, schematic(("lower_left", "lower_right"), ("upper_left", "upper_right"))
