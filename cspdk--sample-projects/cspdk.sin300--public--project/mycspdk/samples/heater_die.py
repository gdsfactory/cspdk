"""Compare SiN300 heaters on matched C- and O-band interferometers."""

import re
from functools import partial
from pathlib import Path

import gdsfactory as gf
from cspdk.sin300 import LAYER, PDK, cells


@gf.cell
def heated_straight(
    length: float = 1000,
    cross_section: str = "xs_nc",
    heater_length: float = 200,
    heater_width: float = 2,
) -> gf.Component:
    """Centre an MPW 14 heater on a waveguide, with the probe pads above it."""
    c = gf.Component()
    wg = c << cells.straight(length=length, cross_section=cross_section)
    heater = c << cells.heater(length=heater_length, width=heater_width)
    heater.dx = wg.dx
    if heater.dxsize > length:
        raise ValueError("The heater and its contacts must fit on the straight.")
    c.add_ports(wg.ports)
    c.add_ports(heater.ports)
    return c


@gf.cell
def heater_mzi(
    band: str = "C", heater_length: float = 200, heater_width: float = 2
) -> gf.Component:
    """Route three fibres to an MZI. Set heater_width to zero for a passive reference."""
    if band not in ("C", "O"):
        raise ValueError("Select C or O band.")
    suffix = "nc" if band == "C" else "no"
    xs = f"xs_{suffix}"
    upper_arm = partial(
        heated_straight, heater_length=heater_length, heater_width=heater_width
    )
    mzi = gf.c.mzi(
        delta_length=100,
        length_x=1000,
        length_y=50,
        straight_x_top=upper_arm if heater_width else cells.straight,
        straight=cells.straight,
        bend=cells.bend_euler,
        splitter=f"mmi1x2_{suffix}",
        combiner=f"mmi2x2_{suffix}",
        port_e1_combiner="o3",
        port_e0_combiner="o4",
        cross_section=xs,
    )
    return gf.routing.add_fiber_array(
        component=mzi,
        grating_coupler=f"grating_coupler_rectangular_{suffix}",
        cross_section=xs,
        port_names=("o1", "o3", "o2"),
        pitch=127,
        with_loopback=False,
    )


@gf.cell
def heater_die() -> gf.Component:
    """MPW 14 die with a passive reference and two filament widths in each row."""
    c = gf.Component()
    c << cells.rectangle(size=(11470, 15450), centered=True, port_type=None)
    for band, y in (("C", 6000), ("O", -1200)):
        for row, length in enumerate((200, 400, 800)):
            for column, width in enumerate((0, 0.9, 2.0)):
                name = f"{band}{length}_W{int(width * 1000)}"
                device = c.add_ref(heater_mzi(band, length, width), name=name)
                device.dx = (column - 1) * 3200
                device.dymin = y - row * 2400 - 700
                c.add_ports(device.ports, prefix=f"{name}_")

                label = c << gf.c.text_rectangular(text=name, size=40, layer=LAYER.LBL)
                label.dx = device.dx
                label.dymin = device.dymin + 1550
    return c


def write_heater_die(path: str | Path, institution: str) -> Path:
    """Write the heater die with the institution name in its top cell."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", institution):
        raise ValueError("Use letters A-Z, a-z, digits or underscores for institution.")
    top = gf.Component(f"Cell0_{institution}")
    top << heater_die()
    return top.write_gds(path, with_metadata=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--institution", help="Write heater_die.gds with a Cell0_ top cell."
    )
    args = parser.parse_args()
    PDK.activate()
    if args.institution is not None:
        write_heater_die("heater_die.gds", args.institution)
    else:
        heater_die().show()
