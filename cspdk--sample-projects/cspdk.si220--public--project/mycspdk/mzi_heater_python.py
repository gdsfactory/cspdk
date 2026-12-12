"""A Si220 thermo-optic MZI and its fibre and probe interfaces."""

import gdsfactory as gf
from cspdk.si220 import PDK, cells

from mycspdk._probes import add_probe


@gf.cell
def mzi_heater_python(dL: float = 10, length_heater: float = 100) -> gf.Component:
    """MZI with a heater on the upper arm and two north-facing contacts.

    Args:
        dL: Total length of the two vertical delay segments in µm.
        length_heater: Length of the heated straight in µm.
    """
    c = gf.Component()
    splitter = c.add_ref(cells.mmi2x2(), name="splitter")
    combiner = c.add_ref(cells.mmi2x2(), name="combiner")

    # The optimisation notebook varies the two vertical straights by name.
    delay = cells.straight(length=dL / 2)
    bend = cells.bend_euler()
    b1 = c << bend
    b1.connect("o1", splitter.ports["o3"])
    left = c.add_ref(delay, name="sl")
    left.connect("o1", b1.ports["o2"])
    b2 = c << bend
    b2.connect("o2", left.ports["o2"])

    heater = c.add_ref(cells.straight_heater_metal(length=length_heater), name="heater")
    heater.connect("o1", b2.ports["o1"])

    b3 = c << bend
    b3.connect("o2", heater.ports["o2"])
    right = c.add_ref(delay, name="sr")
    right.connect("o1", b3.ports["o1"])
    b4 = c << bend
    b4.connect("o1", right.ports["o2"])
    combiner.connect("o2", b4.ports["o2"])

    gf.routing.route_single(
        c, splitter.ports["o4"], combiner.ports["o1"], cross_section="strip_cband"
    )

    c.add_ports(combiner.ports.filter(orientation=0))
    c.add_ports(splitter.ports.filter(orientation=180))
    c.add_ports(heater.ports.filter(port_type="electrical"))
    return c


@gf.cell
def mzi_heater_with_pads(dL: float = 10, length_heater: float = 100) -> gf.Component:
    """Route a heated MZI to four C-band gratings and two bond pads.

    The fibre array faces south. From left to right the inputs are o2 and o1
    and the outputs are o4 and o3. Probe the heater at pads e1 and e2.

    Args:
        dL: Total length of the two vertical delay segments in µm.
        length_heater: Length of the heated straight in µm.
    """
    c = gf.Component()
    device = c << cells.add_fiber_array(
        component=mzi_heater_python(dL=dL, length_heater=length_heater),
        grating_coupler=cells.grating_coupler_rectangular,
        port_names=("o2", "o1", "o4", "o3"),
        pitch=127,
        with_loopback=False,
    )
    device.name = "fanout"
    c.add_ports(device.ports.filter(port_type="vertical_te"))

    for terminal, name, side in (("l_e2", "e1", -1), ("r_e2", "e2", 1)):
        contact = device.ports[terminal]
        add_probe(c, contact, name, (device.dx + side * 125, contact.dy + 145))
    return c


if __name__ == "__main__":
    PDK.activate()
    mzi_heater_with_pads().show()
