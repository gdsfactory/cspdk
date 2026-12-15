"""Detect a waveguide intersection that port matching misses.

Each west grating connects to its intended east grating. The two S-bends
swap rows and overlap halfway across the layout without a crossing cell.
Check the silicon layer to see the short. Keep each output on its input
row and route straight across to repair it.
"""

import gdsfactory as gf

from cspdk.si220 import LAYER, cells

OPTIONS = {"short_layers": [tuple(LAYER.WG)]}


def example(*, fixed: bool = False) -> tuple[gf.Component, dict]:
    """Compare two fibre-to-fibre paths, including their physical separation."""
    layout = gf.Component()
    grating = cells.grating_coupler_rectangular()
    for row, rise in enumerate((40, -40)):
        path = cells.straight(length=100) if fixed else cells.bend_s(size=(100, rise))
        route = layout.add_ref(path, name=f"route_{row}")
        route.dmovey(40 * row)
        for side, port in (("west", "o1"), ("east", "o2")):
            name = f"{side}_{row}"
            fibre = layout.add_ref(grating, name=name)
            fibre.connect("o1", route.ports[port])
            layout.add_port(name, port=fibre.ports["o2"])

    # Elvis traces through the two-port routes between these endpoints.
    names = ("west_0", "east_0", "west_1", "east_1")
    expected = {
        "instances": {
            name: {"component": "grating_coupler_rectangular"} for name in names
        },
        "nets": [
            {"p1": "west_0,o1", "p2": "east_0,o1"},
            {"p1": "west_1,o1", "p2": "east_1,o1"},
        ],
        "ports": {name: f"{name},o2" for name in names},
    }
    return layout, expected
