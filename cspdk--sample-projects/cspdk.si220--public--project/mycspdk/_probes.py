"""Wire a Si220 heater terminal to a single accessible pad."""

import gdsfactory as gf


def add_probe(
    chip: gf.Component, contact: gf.Port, name: str, center: tuple[float, float]
) -> None:
    """Face a 90 µm pad towards the heater and expose its centre for probing."""
    pad = gf.c.pad(size=(90, 90), layer="PAD", port_orientations=(-90,))
    probe = chip.add_ref(pad, name=f"P_{name}")
    if center[1] < contact.dy:
        probe.dmirror_y()
    probe.dcenter = center
    flare = chip << gf.c.taper(
        length=40,
        width1=contact.width,
        width2=probe.ports["e1"].width,
        cross_section="metal_routing",
        port_names=("e1", "e2"),
        port_types=("electrical", "electrical"),
    )
    flare.connect("e2", probe.ports["e1"])
    gf.routing.route_single(
        chip,
        contact,
        flare.ports["e1"],
        cross_section=gf.get_cross_section("metal_routing", width=contact.width),
        bend="wire_corner",
        straight="straight_metal",
        port_type="electrical",
        auto_taper=False,
        on_placer_error="error",
    )
    chip.add_port(name, port=probe.ports["pad"])
