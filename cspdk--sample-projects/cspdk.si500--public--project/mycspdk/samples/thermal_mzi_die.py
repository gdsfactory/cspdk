"""Si500 two-input thermal interferometers and matching passive references."""

from typing import NamedTuple

import gdsfactory as gf
from cspdk.si500 import LAYER, PDK, cells


@gf.cell
def heated_arm(length: float = 600, cross_section: str = "xs_rc500") -> gf.Component:
    """Align two 20 µm contacts with the packaging die's 300 µm pad pitch."""
    if length < 320:
        raise ValueError("The heater and contacts need 320 µm of straight waveguide.")

    c = gf.Component()
    rib = c << cells.straight(length=length, cross_section=cross_section)
    c.add_ports(rib.ports)
    heater = c << gf.c.straight(length=280, cross_section="heater_metal_si500")
    heater.dx = rib.dx

    # Pad metal overlaps the heater at the contacts. No via mask is needed.
    contact = gf.c.via_stack(
        size=(20, 20),
        layers=(LAYER.HEATER, LAYER.PAD),
        vias=(None, None),
        port_orientations=(90,),
    )
    left, right = c << contact, c << contact
    left.dxmax = heater.dxmin
    right.dxmin = heater.dxmax
    c.add_port("e1", port=left.ports["e2"])
    c.add_port("e2", port=right.ports["e2"])
    c.flatten()
    return c


def _connect_probe(
    c: gf.Component, contact: gf.Port, pad: gf.Port, ref: gf.ComponentReference
) -> None:
    """Route a heater terminal to the inner edge of one template pad."""
    probe = gf.c.pad(
        layer=LAYER.PAD, size=(ref.dxsize, ref.dysize), port_orientations=(-90,)
    )
    flare = gf.c.taper(
        length=100,
        width1=contact.width,
        width2=pad.width,
        cross_section="metal_routing",
        port_names=("e1", "e2"),
        port_types=("electrical", "electrical"),
    )
    lead = c << flare
    lead.connect("e2", pad)
    gf.routing.route_single(
        c,
        contact,
        lead.ports["e1"],
        cross_section=gf.get_cross_section("metal_routing", width=contact.width),
        straight=gf.c.straight,
        bend="wire_corner",
        port_type="electrical",
        auto_taper=False,
        on_placer_error="error",
    )
    # Retain only the connected edge and probe centre in the netlist.
    ref.cell = probe
    c.add_port(pad.name, port=ref.ports["pad"])


class FilterRow(NamedTuple):
    """Place a four-port device at the first of two rows, below a pad pair if given."""

    row: int
    name: str
    component: gf.Component
    first_pad: int | None = None


def _mzi(delay: float, heated: bool) -> gf.Component:
    """Extend the lower arm and optionally place a heater on the upper arm."""
    return gf.c.mzi2x2_2x2(
        length_x=600,
        length_y=25,
        delta_length=delay,
        splitter=cells.mmi2x2_rc,
        combiner=cells.mmi2x2_rc,
        bend=cells.bend_circular_rc,
        straight=cells.straight_rc,
        straight_x_top=heated_arm if heated else cells.straight_rc,
        cross_section="xs_rc500",
    )


def _package(devices: list[FilterRow]) -> gf.Component:
    """Route six four-port devices, two straight references and independent probe pairs."""
    c = cells.die().dup()
    ports = {p.name: p for p in c.ports}
    c.ports.clear()

    # Promote fibre and probe centres instead of the template's inner edges.
    gratings = {
        ref.ports["o1"].dcenter: ref.ports["o2"]
        for ref in c.insts
        if ref.ports.filter(port_type="vertical_te")
    }
    pads = {
        ref.ports["e4"].dcenter: ref
        for ref in c.insts
        if ref.ports.filter(port_type="pad")
    }
    for name, port in ports.items():
        if port.port_type == "optical":
            c.add_port(name, port=gratings.pop(port.dcenter))
    for fibre in gratings.values():
        side = "W" if fibre.dx < 0 else "E"
        end = "north" if fibre.dy > 0 else "south"
        c.add_port(f"{side}_loop_{end}", port=fibre)

    def route(start: gf.Port, end: gf.Port) -> None:
        gf.routing.route_single(
            c,
            start,
            end,
            cross_section="xs_rc500",
            bend="bend_circular_rc",
            on_placer_error="error",
        )

    for row in (0, 13):
        route(ports[f"W{row}"], ports[f"E{row}"])

    for row, name, part, first_pad in devices:
        device = c.add_ref(part, name=name)
        pair = (
            []
            if first_pad is None
            else [ports[f"N{first_pad}"], ports[f"N{first_pad + 1}"]]
        )
        device.dx = (pair[0].dx + pair[1].dx) / 2 if pair else 0
        # Align on the input pair so metal never shifts the optical route.
        y = (ports[f"W{row}"].dy + ports[f"W{row + 1}"].dy) / 2
        device.dmovey(y - (device.ports["o1"].dy + device.ports["o2"].dy) / 2)
        route(device.ports["o1"], ports[f"W{row}"])
        route(device.ports["o2"], ports[f"W{row + 1}"])
        route(device.ports["o4"], ports[f"E{row}"])
        route(device.ports["o3"], ports[f"E{row + 1}"])

        label = c << gf.c.text_rectangular(name, size=8, layer=LAYER.LBL)
        label.dcenter = (device.dx, y if pair else y - 60)
        contacts = sorted(
            device.ports.filter(port_type="electrical"), key=lambda p: p.dx
        )
        if contacts:
            tag = c << gf.c.text_rectangular(name, size=5, layer=LAYER.LBL)
            tag.dcenter = (device.dx, pair[0].dy + 100)
            for contact, pad in zip(contacts, pair, strict=True):
                _connect_probe(c, contact, pad, pads.pop(pad.dcenter))

    # Preserve the spare packaging pads without introducing open circuit ports.
    for unused in pads.values():
        unused.flatten()
    return c


@gf.cell
def thermal_mzi_die() -> gf.Component:
    """Route three pairs of 2×2 MZIs, straight references and six probe pads."""
    devices = []
    for i, (delay, first_pad) in enumerate(((0, 7), (50, 15), (100, 23))):
        for heated in (False, True):
            row = (7 if heated else 1) + 2 * i
            name = f"H{delay}" if heated else f"P{delay}"
            devices.append(FilterRow(row, name, _mzi(delay, heated), first_pad))
    return _package(devices)


if __name__ == "__main__":
    PDK.activate()
    thermal_mzi_die().show()
