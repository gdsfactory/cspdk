"""Si340 C-band MZIs with a sweep of heater lengths and passive references."""

from functools import partial

import gdsfactory as gf
from cspdk.si340 import LAYER, PDK, cells

DELAYS_UM = (0, 50, 100)


@gf.cell
def heated_arm(
    length: float = 600, heater_length: float = 200, cross_section: str = "xs_sc340"
) -> gf.Component:
    """Centre a TiN filament on a strip, with direct metal contacts at both ends."""
    if not 10 <= heater_length <= length - 40:
        raise ValueError("Allow a 10 µm pad gap and room for two 20 µm contacts.")

    c = gf.Component()
    wg = c << cells.straight(length=length, cross_section=cross_section)
    c.add_ports(wg.ports)
    filament = c << gf.c.straight(
        length=heater_length, cross_section="heater_metal_si340"
    )
    filament.dx = wg.dx

    # The pad metal lands directly on TiN, with no via mask.
    contact = gf.c.via_stack(
        size=(20, 20),
        layers=(LAYER.HEATER, LAYER.PAD),
        vias=(None, None),
        port_orientations=(90,),
    )
    left, right = c << contact, c << contact
    left.dxmax = filament.dxmin
    right.dxmin = filament.dxmax
    c.add_port("e1", port=left.ports["e2"])
    c.add_port("e2", port=right.ports["e2"])
    c.flatten()
    return c


@gf.cell
def rib_grating_with_transition() -> gf.Component:
    """Feed a C-band rib grating from the strip MZI through a 200 µm transition."""
    c = gf.Component()
    transition = c << cells.taper_rib_to_strip()
    transition.drotate(180)
    transition.dxmin = 0
    grating = c << cells.grating_coupler_rectangular_rc()
    grating.connect("o1", transition.ports["o1"])
    c.add_port("o1", port=transition.ports["o2"])
    c.add_port("o2", port=grating.ports["o2"])
    return c


@gf.cell
def thermal_mzi(heater_length: float = 200, delta_length: float = 50) -> gf.Component:
    """A three-fibre MZI. Set heater_length to zero for a matching passive device."""
    top = (
        partial(heated_arm, heater_length=heater_length)
        if heater_length
        else cells.straight_sc
    )
    mzi = gf.c.mzi(
        delta_length=delta_length,
        length_y=50,
        length_x=600,
        straight_x_top=top,
        splitter=cells.mmi1x2_sc,
        combiner=cells.mmi2x2_sc,
        port_e1_combiner="o3",
        port_e0_combiner="o4",
        cross_section="xs_sc340",
        bend=cells.bend_circular_sc,
        straight=cells.straight_sc,
    )
    c = gf.routing.add_fiber_array(
        component=mzi,
        grating_coupler=rib_grating_with_transition,
        cross_section="xs_sc340",
        port_names=("o1", "o3", "o2"),
        pitch=127,
        with_loopback=False,
    )
    if not heater_length:
        return c

    contacts = sorted(c.ports.filter(port_type="electrical"), key=lambda p: p.dx)
    fibres = list(c.ports.filter(port_type="vertical_te"))
    c.ports.clear()
    c.add_ports(fibres)
    pad = gf.c.pad(layer=LAYER.PAD, size=(100, 100), port_orientations=(-90,))
    taper = gf.c.taper(
        length=40,
        width1=20,
        width2=100,
        cross_section="metal_routing",
        port_names=("e1", "e2"),
        port_types=("electrical", "electrical"),
    )
    for contact, dx, name in zip(contacts, (-250, 250), ("e1", "e2"), strict=True):
        bond = c << pad
        bond.dx = mzi.dx + dx
        bond.dymin = contact.dy + 150
        lead = c << taper
        lead.connect("e2", bond.ports["e1"])
        gf.routing.route_single(
            c,
            contact,
            lead.ports["e1"],
            cross_section=gf.get_cross_section("metal_routing", width=contact.width),
            bend="wire_corner",
            straight=gf.c.straight,
            auto_taper=False,
            port_type="electrical",
            on_placer_error="error",
        )
        c.add_port(name, port=bond.ports["pad"])
    return c


@gf.cell
def thermal_mzi_die() -> gf.Component:
    """Half die with four heater lengths per row, including a passive reference."""
    c = gf.Component()
    c << cells.rectangle(size=(5500, 4900), centered=True, port_type=None)
    for row, delay in enumerate(DELAYS_UM):
        for column, length in enumerate((0, 100, 200, 400)):
            name = f"H{length}_D{delay}"
            device = c.add_ref(
                thermal_mzi(heater_length=length, delta_length=delay), name=name
            )
            device.dx = (column - 1.5) * 1270
            device.dymin = 1500 * (1 - row) - 600
            c.add_ports(device.ports, prefix=f"{name}_")

            label = c.add_ref(
                gf.c.text_rectangular(
                    text=f"H{length} D{delay}", size=20, layer=LAYER.LBL
                ),
                name=f"label_{name}",
            )
            label.dx = device.dx
            label.dymin = device.dymin + 1200
    return c


if __name__ == "__main__":
    PDK.activate()
    thermal_mzi_die().show()
