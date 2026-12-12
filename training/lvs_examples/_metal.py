"""Single-terminal pads and Si220 metal routes for the electrical LVS lessons."""

import gdsfactory as gf

from cspdk.si220 import LAYER, cells


def pad(c: gf.Component, name: str, point: tuple[float, float], angle: int) -> gf.Port:
    """Place the pad's only wire port at point, facing angle in degrees."""
    terminal = gf.c.pad(
        size=(90, 90), layer=LAYER.PAD, port_orientation=None, port_orientations=(0,)
    )
    ref = c.add_ref(terminal, name=name)
    ref.drotate(angle)
    ref.dmove(ref.ports["e1"].dcenter, point)
    return ref.ports["e1"]


def route(c: gf.Component, start: gf.Port, end: gf.Port, waypoints=None) -> None:
    """Connect two 90 µm pad edges with a 10 µm metal trace."""
    gf.routing.route_single(
        c,
        start,
        end,
        waypoints=waypoints,
        cross_section="metal_routing",
        straight=cells.straight_metal,
        bend=cells.wire_corner,
        port_type="electrical",
        auto_taper=False,
        allow_width_mismatch=True,
        on_placer_error="error",
    )


def schematic(*pairs: tuple[str, str]) -> dict:
    """Specify pad connectivity without the intermediate routing cells."""
    return {
        "instances": {name: {"component": "pad"} for pair in pairs for name in pair},
        "nets": [{"p1": f"{a},e1", "p2": f"{b},e1"} for a, b in pairs],
        "ports": {},
    }


def parallel_traces(lower: gf.Component) -> gf.Component:
    """Place two named wires and their landing pads on a 200 µm pitch."""
    c = gf.Component()
    for name, y, trace in (
        ("lower", 0, lower),
        ("upper", 200, cells.straight_metal(length=300)),
    ):
        wire = c.add_ref(trace, name=name)
        wire.dmovey(y)
        pad(c, f"{name}_left", (0, y), 0)
        pad(c, f"{name}_right", (300, y), 180)
    return c
